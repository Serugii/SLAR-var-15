"""
matrix.py — дані системи Ax = b, варіант № 15.

Містить:
  * винятки (ValidationError, SingularMatrixError, ZeroDiagonalError);
  * клас LinearSystem і генератор системи за варіантом;
  * завантаження / збереження системи (CSV/TXT/JSON) та валідацію;
  * перевірку діагональної переваги;
  * допоміжні функції аналізу (cond, спектральні радіуси) та еталонний розв'язок
    numpy.linalg.solve (ТІЛЬКИ для перевірки, у методах розв'язання не використовується).

Індексація в математичних формулах — 1..n, у коді — 0..n-1.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

import numpy as np

MAX_FILE_N = 200            # максимальний розмір системи, завантаженої з файлу
SINGULAR_REL_TOL = 1e-12    # відносний поріг виродженості: tol = 1e-12 * ||A||_inf


# --------------------------------------------------------------------------- #
# Винятки
# --------------------------------------------------------------------------- #
class ValidationError(ValueError):
    """Некоректні вхідні дані (форма, розмір, NaN/Inf, формат файлу)."""


class SingularMatrixError(ArithmeticError):
    """Матриця вироджена (головний елемент менший за поріг)."""

    def __init__(self, message: str, step: Optional[int] = None, pivot: Optional[float] = None):
        super().__init__(message)
        self.step = step
        self.pivot = pivot


class ZeroDiagonalError(ArithmeticError):
    """Нульовий діагональний елемент: ітераційні методи неможливі без перестановки рядків."""

    def __init__(self, index: int):
        super().__init__(
            f"Нульовий діагональний елемент a[{index + 1}][{index + 1}]: "
            f"методи Якобі/Зейделя неможливі, переставте рядки матриці."
        )
        self.index = index


# --------------------------------------------------------------------------- #
# Система
# --------------------------------------------------------------------------- #
def validate_system(A, b):
    """Перевіряє A (n×n) і b (n); повертає нові масиви float64 (копії)."""
    try:
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Дані мають бути числовими: {exc}") from exc
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[0] != A.shape[1]:
        raise ValidationError(f"Матриця A має бути квадратною n×n, отримано форму {A.shape}.")
    if b.ndim == 2 and 1 in b.shape:
        b = b.reshape(-1)
    if b.ndim != 1 or b.shape[0] != A.shape[0]:
        raise ValidationError(
            f"Розмір вектора b ({b.shape}) не відповідає розміру матриці A ({A.shape})."
        )
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        raise ValidationError("Дані містять NaN або Inf.")
    return A, b


@dataclass
class LinearSystem:
    """Контейнер системи Ax = b (x_exact — необов'язковий точний розв'язок)."""
    A: np.ndarray
    b: np.ndarray
    x_exact: Optional[np.ndarray] = None
    d: Optional[float] = None
    source: str = "variant"      # "variant" або "file"
    name: str = ""

    def __post_init__(self):
        self.A, self.b = validate_system(self.A, self.b)
        if self.x_exact is not None:
            self.x_exact = np.array(self.x_exact, dtype=float).reshape(-1)
            if self.x_exact.shape[0] != self.n:
                raise ValidationError("Довжина x_exact не збігається з n.")

    @property
    def n(self) -> int:
        return self.A.shape[0]


def generate_system(n: int, d: float = 1.0) -> LinearSystem:
    """
    Система за варіантом № 15 (i, j = 1..n):
        a_ij = 0.8^|i-j|            (i != j)
        a_ii = sum_{j != i} |a_ij| + d
        x*_i = 1 / i,  b = A · x*
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValidationError("n має бути натуральним числом.")
    d = float(d)
    if not np.isfinite(d) or d < 0:
        raise ValidationError("Параметр d має бути скінченним і невід'ємним.")
    idx = np.arange(1, n + 1)
    A = 0.8 ** np.abs(idx[:, None] - idx[None, :]).astype(float)
    np.fill_diagonal(A, 0.0)
    np.fill_diagonal(A, np.abs(A).sum(axis=1) + d)
    x_exact = 1.0 / idx
    return LinearSystem(A=A, b=A @ x_exact, x_exact=x_exact, d=d,
                        source="variant", name=f"Варіант 15, n={n}, d={d:g}")


# --------------------------------------------------------------------------- #
# Файли: CSV/TXT (n; n рядків A; рядок b; [рядок x_exact]) та JSON
# --------------------------------------------------------------------------- #
def _numbers(line: str, lineno: int) -> List[float]:
    out = []
    for tok in (t for t in re.split(r"[,;\s]+", line.strip()) if t):
        try:
            out.append(float(tok.replace(",", ".") if tok.count(",") == 1 and ";" in line else tok))
        except ValueError:
            raise ValidationError(f"Рядок {lineno}: «{tok}» не є числом.") from None
    return out


def load_system(path) -> LinearSystem:
    """Завантажує систему з CSV/TXT/JSON. Піднімає ValidationError при помилках."""
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"Файл не знайдено: {p}")
    text = p.read_text(encoding="utf-8")
    x_exact = None
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(text)
            n_decl, A, b = data["n"], data["A"], data["b"]
            x_exact = data.get("x_exact")
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValidationError(f"Некоректний JSON (потрібні поля n, A, b): {exc}") from exc
    else:
        lines = [(i + 1, ln) for i, ln in enumerate(text.splitlines())
                 if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            raise ValidationError("Файл порожній.")
        first = _numbers(lines[0][1], lines[0][0])
        if len(first) != 1 or first[0] != int(first[0]):
            raise ValidationError("Перший рядок має містити одне ціле число n.")
        n_decl = int(first[0])
        if not 2 <= n_decl <= MAX_FILE_N:
            raise ValidationError(f"n має бути в межах 2…{MAX_FILE_N}, отримано {n_decl}.")
        body = lines[1:]
        if len(body) not in (n_decl + 1, n_decl + 2):
            raise ValidationError(
                f"Очікується {n_decl} рядків матриці та рядок b, знайдено {len(body)} рядків даних.")
        rows = [_numbers(ln, no) for no, ln in body]
        A, b = rows[:n_decl], rows[n_decl]
        if len(rows) == n_decl + 2:
            x_exact = rows[n_decl + 1]
    try:
        n_decl = int(n_decl)
    except (TypeError, ValueError) as exc:
        raise ValidationError("n має бути цілим числом.") from exc
    if not 2 <= n_decl <= MAX_FILE_N:
        raise ValidationError(f"n має бути в межах 2…{MAX_FILE_N}, отримано {n_decl}.")
    A, b = validate_system(A, b)
    if A.shape[0] != n_decl:
        raise ValidationError(f"Заявлене n={n_decl}, але розмір матриці {A.shape[0]}.")
    return LinearSystem(A=A, b=b, x_exact=x_exact, d=None, source="file", name=p.name)


def save_system(system: LinearSystem, path) -> None:
    """Зберігає систему: .json або .csv/.txt (формат див. load_system)."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = {"n": system.n, "A": system.A.tolist(), "b": system.b.tolist()}
        if system.x_exact is not None:
            data["x_exact"] = system.x_exact.tolist()
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    lines = [str(system.n)]
    lines += [",".join(repr(float(v)) for v in row) for row in system.A]
    lines.append(",".join(repr(float(v)) for v in system.b))
    if system.x_exact is not None:
        lines.append(",".join(repr(float(v)) for v in system.x_exact))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Діагональна перевага
# --------------------------------------------------------------------------- #
class DominanceKind(Enum):
    STRICT = "строга діагональна перевага"
    WEAK = "нестрога діагональна перевага"
    NONE = "діагональної переваги немає"
    ZERO_DIAGONAL = "є нульовий діагональний елемент"


@dataclass
class DominanceReport:
    kind: DominanceKind
    row_status: List[str]     # "strict" | "weak" | "none" | "zero" для кожного рядка
    margin: float             # min_i (|a_ii| - sum_{j!=i}|a_ij|)

    @property
    def message(self) -> str:
        base = f"{self.kind.value} (мінімальний запас {self.margin:.4g})"
        if self.kind is DominanceKind.STRICT:
            return base + ": збіжність Якобі/Зейделя гарантована"
        if self.kind is DominanceKind.WEAK:
            return base + ": збіжність можлива, але не гарантована"
        if self.kind is DominanceKind.NONE:
            return base + ": збіжність НЕ гарантована"
        return base + ": потрібна перестановка рядків"


def check_diagonal_dominance(A) -> DominanceReport:
    """Перевірка діагональної переваги за рядками (схема 3.4 проєктної документації)."""
    A = np.asarray(A, dtype=float)
    status: List[str] = []
    margin = np.inf
    for i in range(A.shape[0]):
        dg = abs(A[i, i])
        s = np.abs(A[i]).sum() - dg
        diff = dg - s
        margin = min(margin, diff)
        tol = 1e-12 * max(dg, s, 1e-300)
        if dg == 0.0:
            status.append("zero")
        elif diff > tol:
            status.append("strict")
        elif diff >= -tol:
            status.append("weak")
        else:
            status.append("none")
    if "zero" in status:
        kind = DominanceKind.ZERO_DIAGONAL
    elif all(s == "strict" for s in status):
        kind = DominanceKind.STRICT
    elif all(s in ("strict", "weak") for s in status) and "strict" in status:
        kind = DominanceKind.WEAK
    else:
        kind = DominanceKind.NONE
    return DominanceReport(kind, status, float(margin))


# --------------------------------------------------------------------------- #
# Виродженість, аналіз і еталон
# --------------------------------------------------------------------------- #
def singularity_tolerance(A) -> float:
    """Поріг виродженості tol = 1e-12 · ||A||_inf (використовується в методі Гаусса)."""
    return SINGULAR_REL_TOL * float(np.max(np.abs(np.asarray(A, float)).sum(axis=1)))


def condition_number(A) -> float:
    """cond₂(A) — лише для звіту."""
    return float(np.linalg.cond(np.asarray(A, float)))


def spectral_radius_jacobi(A) -> float:
    """ρ(−D⁻¹(L+U)) — швидкість збіжності Якобі (лише аналіз)."""
    A = np.asarray(A, float)
    D = np.diag(A)
    if np.any(D == 0):
        return float("nan")
    B = -(A - np.diag(D)) / D[:, None]
    return float(np.max(np.abs(np.linalg.eigvals(B))))


def spectral_radius_seidel(A) -> float:
    """ρ(−(D+L)⁻¹U) — швидкість збіжності Зейделя (лише аналіз)."""
    A = np.asarray(A, float)
    if np.any(np.diag(A) == 0):
        return float("nan")
    B = -np.linalg.solve(np.tril(A), np.triu(A, 1))   # діагностика, не метод розв'язання
    return float(np.max(np.abs(np.linalg.eigvals(B))))


def reference_solve(A, b) -> np.ndarray:
    """Еталон numpy.linalg.solve — ТІЛЬКИ для перевірки результатів власних методів."""
    A, b = validate_system(A, b)
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError(f"numpy.linalg.solve: матриця вироджена ({exc})") from exc
