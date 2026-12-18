"""
methods.py — методи розв'язання СЛАР Ax = b (власні реалізації, без linalg.solve):

  * gauss_solve  — Гаусс з частковим вибором головного елемента (за модулем у стовпці),
                   перевірка виродженості, опційний запис кроків для анімації;
  * jacobi_solve — метод Якобі;
  * seidel_solve — метод Зейделя.

Кожен метод повертає SolveResult: розв'язок x, кількість ітерацій, історію норми
нев'язки ‖b − A·x_k‖₂, час виконання та статус.
Критерій зупинки ітерацій: ‖r_k‖₂ ≤ ε·‖b‖₂ (відносна нев'язка).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from matrix import (SingularMatrixError, ValidationError, ZeroDiagonalError,
                    singularity_tolerance, validate_system)

DIVERGENCE_FACTOR = 1e12   # res > 1e12·max(res0, ‖b‖) вважається розбіжністю

METHOD_NAMES = {"gauss": "Гаусс", "jacobi": "Якобі", "seidel": "Зейдель"}


class Status(Enum):
    OK = "розв'язано (прямий метод)"
    CONVERGED = "збіжність досягнута"
    MAX_ITER = "вичерпано ліміт ітерацій"
    DIVERGED = "розбіжність"


@dataclass
class GaussStep:
    """Знімок стану методу Гаусса для анімації."""
    kind: str                       # start | pivot | swap | eliminate | back
    k: int                          # номер кроку (0-based); для back — індекс обчислюваного x_i
    pivot_row: Optional[int]
    pivot_col: Optional[int]
    row: Optional[int]              # інший рядок (партнер обміну / рядок, що обнуляється)
    matrix: np.ndarray              # копія розширеної матриці [A|b]
    note: str
    x: Optional[np.ndarray] = None  # часткова відповідь при зворотному ході


@dataclass
class IterStep:
    """Знімок ітерації Якобі/Зейделя."""
    k: int
    x: np.ndarray
    res: float


@dataclass
class SolveResult:
    method: str                     # "gauss" | "jacobi" | "seidel"
    x: np.ndarray
    iterations: int                 # для Гаусса = 0 (прямий метод)
    residual_history: List[float]   # ‖r_k‖₂, k = 0..K (для Гаусса — одне значення)
    time_s: float
    status: Status
    message: str = ""
    steps: List = field(default_factory=list)

    @property
    def converged(self) -> bool:
        return self.status in (Status.OK, Status.CONVERGED)

    @property
    def residual_norm(self) -> float:
        return float(self.residual_history[-1])

    @property
    def name(self) -> str:
        return METHOD_NAMES[self.method]


# --------------------------------------------------------------------------- #
# Метрики
# --------------------------------------------------------------------------- #
def residual_norm(A, x, b) -> float:
    """‖b − A·x‖₂."""
    return float(np.linalg.norm(np.asarray(b) - np.asarray(A) @ np.asarray(x)))


def error_inf(x, x_exact) -> float:
    """‖x − x*‖∞."""
    return float(np.max(np.abs(np.asarray(x) - np.asarray(x_exact))))


def error_2(x, x_exact) -> float:
    """‖x − x*‖₂."""
    return float(np.linalg.norm(np.asarray(x) - np.asarray(x_exact)))


# --------------------------------------------------------------------------- #
# Метод Гаусса з частковим вибором головного елемента
# --------------------------------------------------------------------------- #
def gauss_solve(A, b, tol: Optional[float] = None, record_steps: bool = False) -> SolveResult:
    """
    Прямий хід: на кроці k головним обирається елемент з найбільшим модулем у стовпці k
    серед рядків k..n-1; якщо |pivot| ≤ tol — SingularMatrixError.
    Зворотний хід: x_i = (b_i − Σ_{j>i} a_ij x_j) / a_ii.
    Вхідні A, b не змінюються.
    """
    A0, b0 = validate_system(A, b)
    n = len(b0)
    if tol is None:
        tol = singularity_tolerance(A0)
    steps: List[GaussStep] = []

    t0 = time.perf_counter()
    Ab = np.hstack([A0, b0[:, None]])      # розширена матриця (нова копія)

    def snap(kind, k, pr, pc, row, note, x=None):
        if record_steps:
            steps.append(GaussStep(kind, k, pr, pc, row, Ab.copy(), note,
                                   None if x is None else x.copy()))

    snap("start", -1, None, None, None, "Розширена матриця [A | b]")
    for k in range(n):
        p = k + int(np.argmax(np.abs(Ab[k:, k])))          # індекс головного елемента
        pivot = Ab[p, k]
        if abs(pivot) <= tol:
            raise SingularMatrixError(
                f"Матриця вироджена: |головний елемент| = {abs(pivot):.3e} ≤ tol = {tol:.3e} "
                f"на кроці {k + 1}.", step=k, pivot=float(pivot))
        snap("pivot", k, p, k, None,
             f"Крок {k + 1}: головний елемент a[{p + 1}][{k + 1}] = {pivot:.6g}")
        if p != k:
            Ab[[k, p]] = Ab[[p, k]]                         # обмін рядків
            snap("swap", k, k, k, p, f"Обмін рядків {k + 1} ↔ {p + 1}")
        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]
            Ab[i, k] = 0.0                                  # точний нуль під діагоналлю
            snap("eliminate", k, k, k, i, f"R{i + 1} := R{i + 1} − ({m:.4g})·R{k + 1}")

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, n] - Ab[i, i + 1:n] @ x[i + 1:]) / Ab[i, i]
        snap("back", i, i, i, None, f"Зворотний хід: x[{i + 1}] = {x[i]:.8g}", x)
    elapsed = time.perf_counter() - t0

    res = residual_norm(A0, x, b0)
    return SolveResult("gauss", x, 0, [res], elapsed, Status.OK,
                       f"Розв'язано; кількість обмінів рядків враховано в кроках; ‖r‖₂ = {res:.3e}",
                       steps)


# --------------------------------------------------------------------------- #
# Спільна частина ітераційних методів
# --------------------------------------------------------------------------- #
def _prepare_iterative(A, b, x0, eps, max_iter):
    A0, b0 = validate_system(A, b)
    n = len(b0)
    if not (np.isfinite(eps) and eps > 0):
        raise ValidationError("Точність ε має бути додатним скінченним числом.")
    if int(max_iter) != max_iter or max_iter < 1:
        raise ValidationError("max_iter має бути натуральним числом.")
    D = np.diag(A0).copy()
    zero = np.flatnonzero(D == 0.0)
    if zero.size:
        raise ZeroDiagonalError(int(zero[0]))
    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float).reshape(-1)
        if x.shape[0] != n or not np.all(np.isfinite(x)):
            raise ValidationError("Початкове наближення x0 має довжину n і скінченні значення.")
    return A0, b0, D, x


def _run_iterations(method, A0, b0, x, eps, max_iter, record_steps, sweep) -> SolveResult:
    nb = float(np.linalg.norm(b0)) or 1.0
    thr = eps * nb
    steps: List[IterStep] = []
    with np.errstate(all="ignore"):
        t0 = time.perf_counter()
        res = float(np.linalg.norm(b0 - A0 @ x))
        res0 = res
        hist = [res]
        if record_steps:
            steps.append(IterStep(0, x.copy(), res))
        k = 0
        while True:
            if res <= thr:
                status = Status.CONVERGED
                msg = f"Збіжність за {k} ітер.: ‖r‖₂ = {res:.3e} ≤ ε·‖b‖₂ = {thr:.3e}"
                break
            if k >= max_iter:
                status = Status.MAX_ITER
                msg = (f"Вичерпано ліміт {max_iter} ітерацій: ‖r‖₂ = {res:.3e} > "
                       f"ε·‖b‖₂ = {thr:.3e}")
                break
            x = sweep(x)
            k += 1
            res = float(np.linalg.norm(b0 - A0 @ x))
            hist.append(res)
            if record_steps:
                steps.append(IterStep(k, x.copy(), res))
            if not np.isfinite(res) or res > DIVERGENCE_FACTOR * max(res0, nb):
                status = Status.DIVERGED
                msg = f"Розбіжність на ітерації {k}: ‖r‖₂ = {res:.3e}"
                break
        elapsed = time.perf_counter() - t0
    return SolveResult(method, x, k, hist, elapsed, status, msg, steps)


# --------------------------------------------------------------------------- #
# Метод Якобі
# --------------------------------------------------------------------------- #
def jacobi_solve(A, b, x0=None, eps: float = 1e-8, max_iter: int = 20000,
                 record_steps: bool = False) -> SolveResult:
    """x_i^(k+1) = (b_i − Σ_{j≠i} a_ij x_j^(k)) / a_ii — лише значення попередньої ітерації."""
    A0, b0, D, x = _prepare_iterative(A, b, x0, eps, max_iter)
    R = A0 - np.diag(D)                    # матриця без діагоналі

    def sweep(x_old):
        return (b0 - R @ x_old) / D

    return _run_iterations("jacobi", A0, b0, x, eps, max_iter, record_steps, sweep)


# --------------------------------------------------------------------------- #
# Метод Зейделя
# --------------------------------------------------------------------------- #
def seidel_solve(A, b, x0=None, eps: float = 1e-8, max_iter: int = 20000,
                 record_steps: bool = False) -> SolveResult:
    """x_i^(k+1) = (b_i − Σ_{j<i} a_ij x_j^(k+1) − Σ_{j>i} a_ij x_j^(k)) / a_ii (на місці)."""
    A0, b0, D, x = _prepare_iterative(A, b, x0, eps, max_iter)
    n = len(b0)

    def sweep(x_cur):
        for i in range(n):
            s = A0[i, :i] @ x_cur[:i] + A0[i, i + 1:] @ x_cur[i + 1:]
            x_cur[i] = (b0[i] - s) / D[i]
        return x_cur

    return _run_iterations("seidel", A0, b0, x, eps, max_iter, record_steps, sweep)


# --------------------------------------------------------------------------- #
# Запуск набору методів
# --------------------------------------------------------------------------- #
def run_methods(A, b, methods: Sequence[str] = ("gauss", "jacobi", "seidel"),
                eps: float = 1e-8, max_iter: int = 20000, record_steps: bool = False,
                x0=None) -> Tuple[Dict[str, SolveResult], Dict[str, str]]:
    """
    Запускає вказані методи. Повертає (results, errors): методи, що завершились
    винятком SingularMatrixError / ZeroDiagonalError, потрапляють у errors[method] = текст.
    """
    results: Dict[str, SolveResult] = {}
    errors: Dict[str, str] = {}
    for key in methods:
        try:
            if key == "gauss":
                results[key] = gauss_solve(A, b, record_steps=record_steps)
            elif key == "jacobi":
                results[key] = jacobi_solve(A, b, x0, eps, max_iter, record_steps)
            elif key == "seidel":
                results[key] = seidel_solve(A, b, x0, eps, max_iter, record_steps)
            else:
                raise ValidationError(f"Невідомий метод: {key}")
        except (SingularMatrixError, ZeroDiagonalError) as exc:
            errors[key] = str(exc)
    return results, errors
