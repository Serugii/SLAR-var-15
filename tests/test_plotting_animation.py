"""Тести автомасштабування осей, проріджування кадрів і контролера анімації."""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from animation import AnimationController, thin_frames
from matrix import generate_system
from methods import run_methods
from plotting import (autoscale_axes, draw_gauss_frame, draw_iter_frame, plot_convergence,
                      plot_solution)


def _ax():
    fig = Figure()
    FigureCanvasAgg(fig)
    return fig, fig.add_subplot(111)


def test_autoscale_linear_covers_data():
    _, ax = _ax()
    ax.plot([1, 2, 3], [10, 20, 30])
    autoscale_axes(ax)
    assert ax.get_xlim()[0] < 1 and ax.get_xlim()[1] > 3
    assert ax.get_ylim()[0] < 10 and ax.get_ylim()[1] > 30


def test_autoscale_log_uses_positive_min():
    _, ax = _ax()
    ax.set_yscale("log")
    ax.plot([0, 1, 2], [1e-3, 1e-6, 0.0 + np.finfo(float).tiny])
    autoscale_axes(ax, log_y=True)
    lo, hi = ax.get_ylim()
    assert 1e-7 < lo < 1e-6 and 1e-3 < hi < 1e-2


def test_autoscale_ignores_skip_lines_but_uses_extra_y():
    _, ax = _ax()
    ax.set_yscale("log")
    ax.plot([0, 1], [1.0, 0.1])
    ax.axhline(1e-8, gid="autoscale-skip")
    autoscale_axes(ax, log_y=True, extra_y=[1e-8])
    assert ax.get_ylim()[0] < 1e-8


def test_autoscale_degenerate_data():
    _, ax = _ax()
    ax.plot([2.0], [5.0])
    autoscale_axes(ax)
    assert ax.get_xlim()[0] < 2 < ax.get_xlim()[1]
    assert ax.get_ylim()[0] < 5 < ax.get_ylim()[1]


def test_thin_frames_keeps_first_last_and_limit():
    frames = list(range(2000))
    t = thin_frames(frames, 500)
    assert len(t) <= 500 and t[0] == 0 and t[-1] == 1999
    assert thin_frames([1, 2, 3], 500) == [1, 2, 3]


def test_animation_controller():
    c = AnimationController()
    c.load(list(range(5)))
    c.play()
    assert c.playing
    ticks = 0
    while c.advance():
        ticks += 1
    assert c.index == 4 and not c.playing and ticks == 3
    c.step(-2)
    assert c.index == 2
    c.first()
    assert c.index == 0
    c.last()
    assert c.index == 4
    c.play()                      # з кінця — перезапуск
    assert c.index == 0 and c.playing
    c.seek(99)
    assert c.index == 4


def test_frames_and_plots_render():
    s = generate_system(5, 1.0)
    res, _ = run_methods(s.A, s.b, record_steps=True)
    fig = Figure()
    FigureCanvasAgg(fig)
    for st in res["gauss"].steps:
        draw_gauss_frame(fig, st, 5)
    for key in ("jacobi", "seidel"):
        for st in res[key].steps[:3]:
            draw_iter_frame(fig, res[key], st, s.x_exact, "x*", 1e-8)
    _, ax = _ax()
    plot_convergence(ax, res, float(np.linalg.norm(s.b)), 1e-8, "t")
    _, ax = _ax()
    plot_solution(ax, s.x_exact, "x*", res, "t")
