"""
experiments.py — серія експериментів для n = 5, 10, 20 і d = 1, 0.1.

Для кожної комбінації (n, d, метод) визначаються: кількість ітерацій, ‖Ax − b‖₂,
‖x − x*‖∞ (і ‖·‖₂), час (медіана за кількома запусками без запису кроків), статус.
Результати зберігаються в results/results.csv, графіки — в results/*.png:
  convergence_d{d}_n{n}.png  — ‖r_k‖₂ від k, лог. масштаб, Якобі і Зейдель разом;
  solution_d{d}_n{n}.png     — x_i від i: точний розв'язок, Гаусс, Якобі, Зейдель.

Запуск:  python experiments.py [--eps 1e-8] [--max-iter 20000] [--repeats 5] [--out results]
"""
from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from matrix import (LinearSystem, SingularMatrixError, condition_number, generate_system,
                    reference_solve, spectral_radius_jacobi, spectral_radius_seidel)
from methods import (METHOD_NAMES, SolveResult, error_2, error_inf, residual_norm, run_methods)
from plotting import plot_convergence, plot_solution

SIZES = (5, 10, 20)
D_VALUES = (1.0, 0.1)
METHOD_ORDER = ("gauss", "jacobi", "seidel")
ROW_FIELDS = ["n", "d", "method", "iterations", "residual_norm", "error_inf", "error_2",
              "time_ms", "status", "cond", "rho_jacobi", "rho_seidel"]


@dataclass
class CaseResult:
    """Результат запуску всіх методів для однієї системи."""
    system: LinearSystem
    eps: float
    max_iter: int
    results: Dict[str, SolveResult]
    errors: Dict[str, str]
    truth: Optional[np.ndarray]        # x* або (якщо x* невідомий) еталон numpy
    truth_label: str
    x_ref: Optional[np.ndarray]        # numpy.linalg.solve — лише для перевірки
    rows: List[dict] = field(default_factory=list)


def _median_time(key: str, system: LinearSystem, eps: float, max_iter: int, repeats: int) -> float:
    """Медіана часу чистого алгоритму (без запису кроків анімації)."""
    ts = []
    for _ in range(max(1, repeats)):
        res, _ = run_methods(system.A, system.b, [key], eps, max_iter, record_steps=False)
        if key in res:
            ts.append(res[key].time_s)
    return statistics.median(ts) if ts else float("nan")


def compute_case(system: LinearSystem, methods: Sequence[str] = METHOD_ORDER, eps: float = 1e-8,
                 max_iter: int = 20000, repeats: int = 5, record_steps: bool = False) -> CaseResult:
    """Запускає методи, порівнює з x* і еталоном numpy, формує рядки таблиці."""
    results, errors = run_methods(system.A, system.b, methods, eps, max_iter, record_steps)
    try:
        x_ref = reference_solve(system.A, system.b)          # лише перевірка
    except SingularMatrixError:
        x_ref = None
    if system.x_exact is not None:
        truth, label = system.x_exact, "точний x*"
    else:
        truth, label = x_ref, "numpy (еталон)"

    cond = condition_number(system.A)
    rho_j, rho_s = spectral_radius_jacobi(system.A), spectral_radius_seidel(system.A)
    rows = []
    for key in methods:
        base = {"n": system.n, "d": system.d, "method": METHOD_NAMES[key],
                "cond": cond, "rho_jacobi": rho_j, "rho_seidel": rho_s}
        if key in results:
            r = results[key]
            t = _median_time(key, system, eps, max_iter, repeats) if repeats > 1 else r.time_s
            base.update(iterations=r.iterations if key != "gauss" else 0,
                        residual_norm=residual_norm(system.A, r.x, system.b),
                        error_inf=error_inf(r.x, truth) if truth is not None else float("nan"),
                        error_2=error_2(r.x, truth) if truth is not None else float("nan"),
                        time_ms=t * 1e3, status=r.status.value)
        else:
            base.update(iterations=None, residual_norm=float("nan"), error_inf=float("nan"),
                        error_2=float("nan"), time_ms=float("nan"), status="ПОМИЛКА: " + errors[key])
        rows.append(base)
    return CaseResult(system, eps, max_iter, results, errors, truth, label, x_ref, rows)


def run_study(sizes=SIZES, d_values=D_VALUES, eps=1e-8, max_iter=20000, repeats=5,
              record_steps=False) -> List[CaseResult]:
    cases = []
    for d in d_values:
        for n in sizes:
            cases.append(compute_case(generate_system(n, d), METHOD_ORDER, eps, max_iter,
                                      repeats, record_steps))
    return cases


def save_csv(rows: Sequence[dict], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: коректно в Excel
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in ROW_FIELDS})


def _save_fig(fig: Figure, path: Path) -> None:
    FigureCanvasAgg(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def save_plots(cases: Sequence[CaseResult], out_dir) -> List[Path]:
    """Окремі PNG: для кожного (d, n) — графік збіжності та графік розв'язку."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in cases:
        n, d = c.system.n, c.system.d
        tag = f"d{d:g}_n{n}"
        fig = Figure(figsize=(7, 4.6))
        plot_convergence(fig.add_subplot(111), c.results, float(np.linalg.norm(c.system.b)), c.eps,
                         f"Збіжність: n = {n}, d = {d:g}")
        p = out_dir / f"convergence_{tag}.png"
        _save_fig(fig, p)
        paths.append(p)
        fig = Figure(figsize=(7, 4.6))
        plot_solution(fig.add_subplot(111), c.truth, c.truth_label, c.results,
                      f"Розв'язок: n = {n}, d = {d:g}")
        p = out_dir / f"solution_{tag}.png"
        _save_fig(fig, p)
        paths.append(p)
    return paths


def format_table(rows: Sequence[dict]) -> str:
    """Текстова таблиця для виводу в консоль / звіт."""
    head = f"{'n':>3} {'d':>4} {'Метод':<8} {'Ітер.':>6} {'‖Ax−b‖₂':>11} {'‖x−x*‖∞':>11} {'Час, мс':>9}  Статус"
    lines = [head, "-" * len(head)]
    for r in rows:
        it = "—" if r["method"] == "Гаусс" else str(r["iterations"])
        lines.append(f"{r['n']:>3} {r['d']:>4g} {r['method']:<8} {it:>6} {r['residual_norm']:>11.3e} "
                     f"{r['error_inf']:>11.3e} {r['time_ms']:>9.3f}  {r['status']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Експерименти: Гаусс / Якобі / Зейдель, варіант 15")
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--max-iter", type=int, default=20000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    if args.max_iter < 20000:
        ap.error("max-iter має бути не меншим за 20000")

    cases = run_study(SIZES, D_VALUES, args.eps, args.max_iter, args.repeats)
    rows = [r for c in cases for r in c.rows]
    out = Path(args.out)
    save_csv(rows, out / "results.csv")
    paths = save_plots(cases, out)
    print(format_table(rows))
    print("\nСпектральні радіуси та число обумовленості:")
    print(f"{'n':>3} {'d':>4} {'cond(A)':>10} {'ρ(Якобі)':>10} {'ρ(Зейдель)':>11}")
    for c in cases:
        r = c.rows[0]
        print(f"{r['n']:>3} {r['d']:>4g} {r['cond']:>10.3f} {r['rho_jacobi']:>10.5f} {r['rho_seidel']:>11.5f}")
    print(f"\nТаблицю збережено: {out / 'results.csv'}; графіків: {len(paths)} (у {out}/)")
    return cases


if __name__ == "__main__":
    main()
