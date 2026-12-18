"""
plotting.py — побудова графіків і кадрів анімації (matplotlib Figure API, без pyplot,
тому модуль однаково працює і в GUI, і при збереженні PNG у experiments.py).

Автомасштабування: autoscale_axes() встановлює межі осей X та Y за min/max фактичних
даних усіх ліній осі (для лог-шкали Y — за мінімумом додатних значень).
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
from matplotlib.patches import Rectangle

from methods import METHOD_NAMES, SolveResult, GaussStep, IterStep

SKIP_GID = "autoscale-skip"          # лінії з цим gid не впливають на межі (пороги, еталони)
TINY = float(np.finfo(float).tiny)   # заміна нульових нев'язок для лог-шкали
LOG_FLOOR = 1e-300                   # значення нижче цього не враховуються в межах лог-осі
COLORS = {"gauss": "tab:blue", "jacobi": "tab:red", "seidel": "tab:green"}

C_PIVOT, C_ROW, C_SWAP = "#ffd54f", "#fff9c4", "#bbdefb"
C_ELIM, C_ZERO, C_COL = "#c8e6c9", "#ffcdd2", "#eeeeee"


# --------------------------------------------------------------------------- #
# Автомасштабування
# --------------------------------------------------------------------------- #
def autoscale_axes(ax, log_y: bool = False, extra_y: Sequence[float] = (), margin: float = 0.06):
    """Встановлює xlim/ylim за min/max даних ліній осі (+ додаткові рівні extra_y)."""
    xs, ys = [], []
    for line in ax.get_lines():
        if line.get_gid() == SKIP_GID:
            continue
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        xs.append(x[ok])
        ys.append(y[ok])
    x_all = np.concatenate(xs) if xs else np.array([])
    y_all = np.concatenate(ys + [np.asarray(list(extra_y), float)]) if (ys or extra_y) else np.array([])
    y_all = y_all[np.isfinite(y_all)]

    if x_all.size:
        lo, hi = float(x_all.min()), float(x_all.max())
        pad = (hi - lo) * margin if hi > lo else 1.0
        ax.set_xlim(lo - pad, hi + pad)

    if log_y:
        y_all = y_all[y_all > LOG_FLOOR]
    if y_all.size:
        lo, hi = float(y_all.min()), float(y_all.max())
        if log_y:
            llo, lhi = np.log10(lo), np.log10(hi)
            pad = (lhi - llo) * margin if lhi > llo else 0.5
            ax.set_ylim(10 ** (llo - pad), 10 ** (lhi + pad))
        else:
            pad = (hi - lo) * margin if hi > lo else (abs(lo) * 0.1 or 1.0)
            ax.set_ylim(lo - pad, hi + pad)


# --------------------------------------------------------------------------- #
# Графіки збіжності та розв'язку
# --------------------------------------------------------------------------- #
def plot_convergence(ax, results: Mapping[str, SolveResult], b_norm: float, eps: float, title: str):
    """‖r_k‖₂ від k, лог-шкала, Якобі і Зейдель разом; лінія порога ε·‖b‖₂."""
    ax.set_yscale("log")
    for key in ("jacobi", "seidel"):
        r = results.get(key)
        if r is None:
            continue
        h = np.maximum(np.asarray(r.residual_history, dtype=float), TINY)
        ax.plot(np.arange(len(h)), h, color=COLORS[key], lw=1.6,
                marker="o" if len(h) <= 40 else None, ms=3,
                label=f"{METHOD_NAMES[key]} (K = {r.iterations})")
    thr = eps * (b_norm if b_norm > 0 else 1.0)
    ax.axhline(thr, color="gray", ls="--", lw=1, gid=SKIP_GID, label=f"ε·‖b‖₂ = {thr:.1e}")
    ax.set_xlabel("Номер ітерації k")
    ax.set_ylabel("‖r_k‖₂  (лог. масштаб)")
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    autoscale_axes(ax, log_y=True, extra_y=[thr])


def plot_solution(ax, truth: Optional[np.ndarray], truth_label: str,
                  results: Mapping[str, SolveResult], title: str):
    """x_i від i: точний (або еталонний) розв'язок і три методи."""
    styles = {
        "gauss": dict(marker="o", ms=7, ls="none", mfc="none", mew=1.4),
        "jacobi": dict(marker="x", ms=8, ls="none", mew=1.6),
        "seidel": dict(marker="+", ms=11, ls="none", mew=1.6),
    }
    n = None
    if truth is not None:
        n = len(truth)
        ax.plot(np.arange(1, n + 1), truth, color="black", lw=1.6, marker="s", ms=9,
                mfc="none", label=truth_label)
    for key in ("gauss", "jacobi", "seidel"):
        r = results.get(key)
        if r is None:
            continue
        n = len(r.x)
        label = METHOD_NAMES[key]
        if truth is not None:
            label += f" (max|Δ| = {np.max(np.abs(r.x - truth)):.1e})"
        ax.plot(np.arange(1, n + 1), r.x, color=COLORS[key], label=label, **styles[key])
    ax.set_xlabel("Індекс i")
    ax.set_ylabel("x_i")
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3)
    if n is not None and n <= 20:
        ax.set_xticks(range(1, n + 1))
    ax.legend(fontsize=8)
    autoscale_axes(ax)


# --------------------------------------------------------------------------- #
# Кадри анімації
# --------------------------------------------------------------------------- #
def _fmt(v: float) -> str:
    return "0" if abs(v) < 1e-12 else f"{v:.3g}"


def draw_gauss_frame(fig, step: GaussStep, n: int):
    """Розширена матриця [A|b] з підсвічуванням головного елемента та поточних рядків."""
    fig.clear()
    ax = fig.add_subplot(111)
    M = step.matrix
    nr, nc = M.shape
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)

    def box(i, j, color):
        ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, edgecolor="none", zorder=0))

    k = step.k
    pivot_cell = None
    if step.kind == "pivot":
        for i in range(k, nr):
            box(i, k, C_COL)                       # стовпець-кандидат
        pivot_cell = (step.pivot_row, step.pivot_col)
    elif step.kind == "swap":
        for j in range(nc):
            box(k, j, C_SWAP)
            box(step.row, j, C_SWAP)
        pivot_cell = (k, k)
    elif step.kind == "eliminate":
        for j in range(nc):
            box(k, j, C_ROW)
            box(step.row, j, C_ELIM)
        box(step.row, k, C_ZERO)                   # занулений елемент
        pivot_cell = (k, k)
    elif step.kind == "back":
        for j in range(nc):
            box(step.pivot_row, j, C_ROW)
        pivot_cell = (step.pivot_row, step.pivot_row)
    if pivot_cell is not None:
        box(pivot_cell[0], pivot_cell[1], C_PIVOT)

    fs = max(4.5, 12 - 0.45 * n)
    for i in range(nr):
        for j in range(nc):
            bold = pivot_cell == (i, j)
            ax.text(j + 0.5, i + 0.5, _fmt(M[i, j]), ha="center", va="center", fontsize=fs,
                    fontweight="bold" if bold else "normal")
    for i in range(nr + 1):
        ax.axhline(i, color="lightgray", lw=0.5)
    for j in range(nc + 1):
        ax.axvline(j, color="lightgray", lw=0.5)
    ax.axvline(nc - 1, color="black", lw=1.2)      # відокремлює стовпець b
    ax.set_xticks(np.arange(nc) + 0.5)
    ax.set_xticklabels([str(j + 1) for j in range(nc - 1)] + ["b"], fontsize=8)
    ax.set_yticks(np.arange(nr) + 0.5)
    ax.set_yticklabels([str(i + 1) for i in range(nr)], fontsize=8)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(step.note, fontsize=11, pad=24)
    if step.x is not None:
        shown = ", ".join(f"{v:.5g}" for v in step.x[step.pivot_row:][:8])
        more = " …" if len(step.x[step.pivot_row:]) > 8 else ""
        ax.set_xlabel(f"Знайдено x[{step.pivot_row + 1}..{n}] = {shown}{more}", fontsize=9)
    fig.tight_layout()


def draw_iter_frame(fig, result: SolveResult, step: IterStep, truth: Optional[np.ndarray],
                    truth_label: str, threshold: float):
    """Ліворуч — поточне наближення x_k проти точного; праворуч — історія нев'язки до кроку k."""
    fig.clear()
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)
    n = len(step.x)
    idx = np.arange(1, n + 1)
    if truth is not None:
        ax1.plot(idx, truth, color="black", ls="--", marker="s", ms=8, mfc="none", label=truth_label)
    ax1.plot(idx, step.x, color=COLORS[result.method], marker="o", ms=5, label=f"x_k, k = {step.k}")
    ax1.set_xlabel("Індекс i")
    ax1.set_ylabel("x_i")
    ax1.set_title(f"{result.name}: наближення", fontsize=10)
    ax1.grid(True, alpha=0.3)
    if n <= 20:
        ax1.set_xticks(idx)
    ax1.legend(fontsize=8)
    autoscale_axes(ax1)

    hist = np.maximum(np.asarray(result.residual_history[: step.k + 1], dtype=float), TINY)
    ax2.set_yscale("log")
    ax2.plot(np.arange(len(hist)), hist, color=COLORS[result.method], marker="o" if len(hist) < 40 else None, ms=3)
    ax2.axhline(threshold, color="gray", ls="--", lw=1, gid=SKIP_GID)
    ax2.set_xlabel("Номер ітерації k")
    ax2.set_ylabel("‖r_k‖₂")
    ax2.set_title(f"Нев'язка: ‖r_k‖₂ = {step.res:.3e}", fontsize=10)
    ax2.grid(True, which="both", alpha=0.3)
    autoscale_axes(ax2, log_y=True, extra_y=[threshold])
    fig.tight_layout()
