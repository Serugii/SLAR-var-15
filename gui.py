"""
gui.py — графічний інтерфейс (tkinter + matplotlib).

Можливості: генерація системи за варіантом № 15 (n = 5/10/20, d = 1/0.1 або довільне d),
завантаження/збереження з файлу, вибір методів, ε та max_iter (≥ 20000), запуск,
дослідження для n = 5, 10, 20, анімація (Гаусс — підсвічування головного елемента;
Якобі/Зейдель — ітерації), 6 графіків (3 збіжності + 3 розв'язки), таблиця порівняння,
експорт PNG/CSV. Обчислення виконуються у фоновому потоці.

Запуск:  python gui.py
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from collections import OrderedDict
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from animation import AnimationController, thin_frames
from experiments import METHOD_ORDER, ROW_FIELDS, CaseResult, compute_case, save_csv
from matrix import (DominanceKind, LinearSystem, SingularMatrixError, ValidationError,
                    ZeroDiagonalError, check_diagonal_dominance, condition_number,
                    generate_system, load_system, save_system)
from methods import METHOD_NAMES
from plotting import draw_gauss_frame, draw_iter_frame, plot_convergence, plot_solution

MIN_MAX_ITER = 20000
ANIM_NAMES = {"Гаусс": "gauss", "Якобі": "jacobi", "Зейдель": "seidel"}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("СЛАР Ax = b: Гаусс, Якобі, Зейдель — варіант 15")
        root.geometry("1380x840")

        self.system: LinearSystem | None = None
        self.cache: "OrderedDict[int, CaseResult]" = OrderedDict()   # n -> результат
        self.rows: dict = {}                                          # (n, d, метод) -> рядок таблиці
        self.anim = AnimationController(fps=10)
        self.anim_case: CaseResult | None = None
        self.anim_key = "gauss"
        self.busy = False
        self.q: "queue.Queue" = queue.Queue()

        self._build_menu()
        self._build_ui()
        self.generate()

    # ------------------------------------------------------------------ UI --
    def _build_menu(self):
        m = tk.Menu(self.root)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Відкрити систему…", command=self.open_file)
        f.add_command(label="Зберегти систему…", command=self.save_file)
        f.add_separator()
        f.add_command(label="Експорт графіків (PNG)…", command=self.export_png)
        f.add_command(label="Експорт таблиці (CSV)…", command=self.export_csv)
        f.add_separator()
        f.add_command(label="Вихід", command=self.root.destroy)
        m.add_cascade(label="Файл", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Про програму", command=lambda: messagebox.showinfo(
            "Про програму",
            "Розв'язання СЛАР методами Гаусса (з вибором головного елемента), Якобі, Зейделя.\n"
            "Варіант 15: a_ij = 0.8^|i−j|, a_ii = Σ|a_ij| + d, x*_i = 1/i."))
        m.add_cascade(label="Допомога", menu=h)
        self.root.config(menu=m)

    def _build_ui(self):
        left = ttk.LabelFrame(self.root, text="Параметри", padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)
        right = ttk.Frame(self.root)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=6, padx=(0, 6))

        self.n_var = tk.IntVar(value=5)
        self.d_var = tk.StringVar(value="1")
        self.eps_var = tk.StringVar(value="1e-8")
        self.maxit_var = tk.StringVar(value=str(MIN_MAX_ITER))
        self.source_var = tk.StringVar(value="Джерело: варіант 15")
        self.method_vars = {k: tk.BooleanVar(value=True) for k in METHOD_ORDER}
        self.anim_var = tk.StringVar(value="Гаусс")

        ttk.Label(left, text="Розмір n:").pack(anchor="w")
        fr = ttk.Frame(left)
        fr.pack(anchor="w")
        for n in (5, 10, 20):
            ttk.Radiobutton(fr, text=str(n), value=n, variable=self.n_var,
                            command=self.generate).pack(side=tk.LEFT, padx=2)

        ttk.Label(left, text="Параметр d:").pack(anchor="w", pady=(8, 0))
        fr = ttk.Frame(left)
        fr.pack(anchor="w")
        for txt in ("1", "0.1"):
            ttk.Radiobutton(fr, text=txt, value=txt, variable=self.d_var,
                            command=self.generate).pack(side=tk.LEFT, padx=2)
        e = ttk.Entry(fr, textvariable=self.d_var, width=6)
        e.pack(side=tk.LEFT, padx=4)
        e.bind("<Return>", lambda _e: self.generate())

        ttk.Label(left, textvariable=self.source_var, foreground="#555").pack(anchor="w", pady=(8, 0))

        ttk.Label(left, text="Методи (запуск):").pack(anchor="w", pady=(8, 0))
        for k in METHOD_ORDER:
            ttk.Checkbutton(left, text=METHOD_NAMES[k], variable=self.method_vars[k]).pack(anchor="w")

        ttk.Label(left, text="Точність ε:").pack(anchor="w", pady=(8, 0))
        ttk.Entry(left, textvariable=self.eps_var, width=12).pack(anchor="w")
        ttk.Label(left, text=f"Макс. ітерацій (≥ {MIN_MAX_ITER}):").pack(anchor="w", pady=(6, 0))
        ttk.Entry(left, textvariable=self.maxit_var, width=12).pack(anchor="w")

        self.btn_generate = ttk.Button(left, text="Згенерувати", command=self.generate)
        self.btn_solve = ttk.Button(left, text="Розв'язати", command=self.solve)
        self.btn_study = ttk.Button(left, text="Дослідити n = 5, 10, 20", command=self.study)
        for b in (self.btn_generate, self.btn_solve, self.btn_study):
            b.pack(fill=tk.X, pady=(8, 0))

        ttk.Label(left, text="Метод для анімації:").pack(anchor="w", pady=(14, 0))
        cb = ttk.Combobox(left, textvariable=self.anim_var, values=list(ANIM_NAMES), state="readonly", width=12)
        cb.pack(anchor="w")
        cb.bind("<<ComboboxSelected>>", lambda _e: self.load_animation())

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill=tk.BOTH, expand=True)

        # --- вкладка «Анімація»
        t1 = ttk.Frame(self.nb)
        self.nb.add(t1, text="Анімація")
        self.fig_anim = Figure(figsize=(8, 5.5))
        self.canvas_anim = FigureCanvasTkAgg(self.fig_anim, master=t1)
        self.canvas_anim.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        ctl = ttk.Frame(t1)
        ctl.pack(fill=tk.X, pady=4)
        for txt, cmd in (("⏮", self.anim_first), ("◀", lambda: self.anim_step(-1)),
                         ("▶ / ⏸", self.anim_toggle), ("▶|", lambda: self.anim_step(1)),
                         ("⏭", self.anim_last)):
            ttk.Button(ctl, text=txt, width=6, command=cmd).pack(side=tk.LEFT, padx=2)
        ttk.Label(ctl, text="  Швидкість (кадрів/с):").pack(side=tk.LEFT)
        self.speed = tk.Scale(ctl, from_=1, to=60, orient=tk.HORIZONTAL, length=180,
                              command=lambda v: setattr(self.anim, "fps", float(v)))
        self.speed.set(10)
        self.speed.pack(side=tk.LEFT)
        self.frame_label = ttk.Label(ctl, text="кадр 0 / 0")
        self.frame_label.pack(side=tk.RIGHT, padx=8)

        # --- вкладки з графіками
        t2 = ttk.Frame(self.nb)
        self.nb.add(t2, text="Збіжність")
        self.fig_conv = Figure(figsize=(12, 4.5))
        self.canvas_conv = FigureCanvasTkAgg(self.fig_conv, master=t2)
        self.canvas_conv.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        t3 = ttk.Frame(self.nb)
        self.nb.add(t3, text="Розв'язок")
        self.fig_sol = Figure(figsize=(12, 4.5))
        self.canvas_sol = FigureCanvasTkAgg(self.fig_sol, master=t3)
        self.canvas_sol.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # --- таблиця
        t4 = ttk.Frame(self.nb)
        self.nb.add(t4, text="Таблиця")
        cols = ("n", "d", "method", "iter", "res", "err", "time", "status")
        heads = ("n", "d", "Метод", "Ітерацій", "‖Ax−b‖₂", "‖x−x*‖∞", "Час, мс", "Статус")
        widths = (40, 50, 80, 80, 110, 110, 80, 320)
        self.tree = ttk.Treeview(t4, columns=cols, show="headings")
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill=tk.BOTH, expand=True)

        self.status_var = tk.StringVar(value="Готово")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor="w").pack(
            side=tk.BOTTOM, fill=tk.X)

    # ---------------------------------------------------------- допоміжне --
    def set_status(self, text: str):
        self.status_var.set(text)

    def show_error(self, text: str):
        self.set_status("Помилка: " + text)
        messagebox.showerror("Помилка", text)

    def _set_buttons(self, state):
        for b in (self.btn_generate, self.btn_solve, self.btn_study):
            b.config(state=state)

    def _parse_d(self) -> float:
        try:
            d = float(self.d_var.get().replace(",", "."))
        except ValueError:
            raise ValidationError("Параметр d має бути числом.") from None
        if not np.isfinite(d) or d < 0:
            raise ValidationError("Параметр d має бути невід'ємним.")
        return d

    def _parse_params(self):
        try:
            eps = float(self.eps_var.get().replace(",", "."))
        except ValueError:
            raise ValidationError("ε має бути числом.") from None
        if not (np.isfinite(eps) and eps > 0):
            raise ValidationError("ε має бути додатним.")
        try:
            max_iter = int(self.maxit_var.get())
        except ValueError:
            raise ValidationError("Максимум ітерацій має бути цілим числом.") from None
        if max_iter < MIN_MAX_ITER:
            raise ValidationError(f"Максимум ітерацій має бути не меншим за {MIN_MAX_ITER}.")
        return eps, max_iter

    def _selected_methods(self):
        return [k for k in METHOD_ORDER if self.method_vars[k].get()]

    # ------------------------------------------------------------ система --
    def generate(self):
        try:
            self.system = generate_system(self.n_var.get(), self._parse_d())
        except ValidationError as exc:
            self.show_error(str(exc))
            return
        self.source_var.set("Джерело: варіант 15")
        self._announce_system()

    def _announce_system(self):
        s = self.system
        rep = check_diagonal_dominance(s.A)
        try:
            cond = f"{condition_number(s.A):.3g}"
        except np.linalg.LinAlgError:
            cond = "—"
        self.set_status(f"{s.name} | {rep.message} | cond(A) = {cond}")

    def open_file(self):
        path = filedialog.askopenfilename(title="Відкрити систему",
                                          filetypes=[("CSV/TXT/JSON", "*.csv *.txt *.json"), ("Усі", "*.*")])
        if not path:
            return
        try:
            self.system = load_system(path)
        except (ValidationError, OSError, UnicodeDecodeError) as exc:
            self.show_error(str(exc))
            return
        self.source_var.set(f"Джерело: файл {self.system.name}")
        if self.system.n in (5, 10, 20):
            self.n_var.set(self.system.n)
        self._announce_system()

    def save_file(self):
        if self.system is None:
            return
        path = filedialog.asksaveasfilename(title="Зберегти систему", defaultextension=".json",
                                            filetypes=[("JSON", "*.json"), ("CSV", "*.csv"), ("TXT", "*.txt")])
        if path:
            try:
                save_system(self.system, path)
                self.set_status(f"Систему збережено: {path}")
            except OSError as exc:
                self.show_error(str(exc))

    # -------------------------------------------------- фонові обчислення --
    def _run_async(self, func, on_done):
        if self.busy:
            return
        self.busy = True
        self._set_buttons(tk.DISABLED)
        self.set_status("Обчислення…")

        def target():
            try:
                self.q.put(("ok", func()))
            except Exception as exc:          # помилки повертаються в головний потік
                self.q.put(("err", exc))

        threading.Thread(target=target, daemon=True).start()
        self.root.after(80, lambda: self._poll(on_done))

    def _poll(self, on_done):
        try:
            kind, payload = self.q.get_nowait()
        except queue.Empty:
            self.root.after(80, lambda: self._poll(on_done))
            return
        self.busy = False
        self._set_buttons(tk.NORMAL)
        if kind == "ok":
            on_done(payload)
        else:
            self.show_error(str(payload))

    def _confirm_dominance(self, system: LinearSystem, methods) -> bool:
        """Перевірка діагональної переваги перед Якобі/Зейделем; False — скасувати запуск."""
        if not any(m in ("jacobi", "seidel") for m in methods):
            return True
        rep = check_diagonal_dominance(system.A)
        if rep.kind is DominanceKind.ZERO_DIAGONAL:
            messagebox.showwarning("Нульова діагональ",
                                   rep.message + ".\nМетоди Якобі/Зейделя буде пропущено, "
                                   "Гаусс (за вибраного) виконається.")
        elif rep.kind in (DominanceKind.NONE, DominanceKind.WEAK):
            return messagebox.askyesno(
                "Немає строгої діагональної переваги",
                rep.message + ".\nЗбіжність ітераційних методів не гарантована. Продовжити?")
        return True

    def solve(self):
        if self.system is None:
            self.generate()
        methods = self._selected_methods()
        if not methods:
            messagebox.showwarning("Методи", "Оберіть хоча б один метод.")
            return
        try:
            eps, max_iter = self._parse_params()
        except ValidationError as exc:
            self.show_error(str(exc))
            return
        system = self.system
        if not self._confirm_dominance(system, methods):
            self.set_status("Запуск скасовано користувачем")
            return
        self._run_async(lambda: [compute_case(system, methods, eps, max_iter, repeats=3,
                                              record_steps=True)],
                        lambda cases: self._apply_cases(cases, current=system.n))

    def study(self):
        methods = self._selected_methods()
        if not methods:
            messagebox.showwarning("Методи", "Оберіть хоча б один метод.")
            return
        try:
            eps, max_iter = self._parse_params()
            d = self._parse_d()
        except ValidationError as exc:
            self.show_error(str(exc))
            return
        self.generate()                       # синхронізує систему з поточними n та d
        if not self._confirm_dominance(generate_system(5, d), methods):
            return
        cur = self.n_var.get()

        def work():
            return [compute_case(generate_system(n, d), methods, eps, max_iter, repeats=3,
                                 record_steps=True) for n in (5, 10, 20)]

        self._run_async(work, lambda cases: self._apply_cases(cases, current=cur))

    # ----------------------------------------------------------- результати --
    def _apply_cases(self, cases, current: int):
        for c in cases:
            self.cache.pop(c.system.n, None)
            self.cache[c.system.n] = c                    # найновіший — в кінці
            for r in c.rows:
                self.rows[(r["n"], r["d"], r["method"])] = r
        self._refresh_table()
        self._refresh_plots()
        self.anim_case = next((c for c in cases if c.system.n == current), cases[-1])
        self.load_animation()
        msgs = []
        for c in cases:
            for k, text in c.errors.items():
                msgs.append(f"{METHOD_NAMES[k]}: {text}")
        if msgs:
            messagebox.showwarning("Попередження", "\n\n".join(msgs))
        c = self.anim_case
        parts = [f"n={c.system.n}"]
        for k in METHOD_ORDER:
            if k in c.results:
                r = c.results[k]
                parts.append(f"{METHOD_NAMES[k]}: " + ("прямий" if k == "gauss" else f"K={r.iterations}")
                             + f", ‖r‖₂={r.residual_norm:.1e}")
        self.set_status("Готово | " + " | ".join(parts))

    def _refresh_table(self):
        self.tree.delete(*self.tree.get_children())
        order = {METHOD_NAMES[k]: i for i, k in enumerate(METHOD_ORDER)}
        for key in sorted(self.rows, key=lambda k: (-(k[1] or 0), k[0], order[k[2]])):
            r = self.rows[key]
            it = "—" if r["method"] == "Гаусс" else ("" if r["iterations"] is None else r["iterations"])
            self.tree.insert("", tk.END, values=(
                r["n"], "" if r["d"] is None else f"{r['d']:g}", r["method"], it,
                f"{r['residual_norm']:.3e}", f"{r['error_inf']:.3e}", f"{r['time_ms']:.3f}", r["status"]))

    def _refresh_plots(self):
        keys = sorted(list(self.cache.keys())[-3:])
        self.fig_conv.clear()
        self.fig_sol.clear()
        for idx, n in enumerate(keys):
            c = self.cache[n]
            d_txt = f", d = {c.system.d:g}" if c.system.d is not None else ""
            ax = self.fig_conv.add_subplot(1, len(keys), idx + 1)
            plot_convergence(ax, c.results, float(np.linalg.norm(c.system.b)), c.eps,
                             f"Збіжність: n = {n}{d_txt}")
            ax2 = self.fig_sol.add_subplot(1, len(keys), idx + 1)
            plot_solution(ax2, c.truth, c.truth_label, c.results, f"Розв'язок: n = {n}{d_txt}")
        self.fig_conv.tight_layout()
        self.fig_sol.tight_layout()
        self.canvas_conv.draw_idle()
        self.canvas_sol.draw_idle()

    # ---------------------------------------------------------------- анімація --
    def load_animation(self):
        self.anim_key = ANIM_NAMES[self.anim_var.get()]
        c = self.anim_case
        self.anim.load([])
        if c is None or self.anim_key not in c.results:
            self.fig_anim.clear()
            self.fig_anim.text(0.5, 0.5, "Немає даних: запустіть «Розв'язати» з обраним методом",
                               ha="center", va="center")
            self.canvas_anim.draw_idle()
            self.frame_label.config(text="кадр 0 / 0")
            return
        steps = c.results[self.anim_key].steps
        self.anim.load(steps if self.anim_key == "gauss" else thin_frames(steps))
        self._draw_frame()

    def _draw_frame(self):
        c, frame = self.anim_case, self.anim.current
        if c is None or frame is None:
            return
        res = c.results[self.anim_key]
        if self.anim_key == "gauss":
            draw_gauss_frame(self.fig_anim, frame, c.system.n)
        else:
            thr = c.eps * (float(np.linalg.norm(c.system.b)) or 1.0)
            draw_iter_frame(self.fig_anim, res, frame, c.truth, c.truth_label, thr)
        self.canvas_anim.draw_idle()
        self.frame_label.config(text=f"кадр {self.anim.index + 1} / {self.anim.count}")

    def anim_toggle(self):
        self.anim.toggle()
        if self.anim.playing:
            self._tick()

    def _tick(self):
        if not self.anim.playing:
            return
        running = self.anim.advance()
        self._draw_frame()
        if running:
            self.root.after(self.anim.delay_ms, self._tick)

    def anim_step(self, delta):
        self.anim.step(delta)
        self._draw_frame()

    def anim_first(self):
        self.anim.first()
        self._draw_frame()

    def anim_last(self):
        self.anim.last()
        self._draw_frame()

    # -------------------------------------------------------------- експорт --
    def export_png(self):
        if not self.cache:
            messagebox.showinfo("Експорт", "Спочатку виконайте розрахунок.")
            return
        path = filedialog.asksaveasfilename(title="Базова назва PNG", defaultextension=".png",
                                            filetypes=[("PNG", "*.png")])
        if path:
            base = path[:-4] if path.lower().endswith(".png") else path
            self.fig_conv.savefig(base + "_convergence.png", dpi=130)
            self.fig_sol.savefig(base + "_solution.png", dpi=130)
            self.set_status(f"Збережено: {base}_convergence.png, {base}_solution.png")

    def export_csv(self):
        if not self.rows:
            messagebox.showinfo("Експорт", "Таблиця порожня.")
            return
        path = filedialog.asksaveasfilename(title="Зберегти таблицю", defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            save_csv(list(self.rows.values()), path)
            self.set_status(f"Таблицю збережено: {path}")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
