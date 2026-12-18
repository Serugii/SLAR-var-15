"""animation.py — контролер відтворення кадрів (не залежить від tkinter, тому тестується окремо)."""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

MAX_FRAMES = 500


def thin_frames(frames: Sequence, max_frames: int = MAX_FRAMES) -> List:
    """Рівномірно проріджує кадри до max_frames, зберігаючи перший і останній."""
    frames = list(frames)
    if len(frames) <= max_frames:
        return frames
    idx = np.unique(np.linspace(0, len(frames) - 1, max_frames).round().astype(int))
    return [frames[i] for i in idx]


class AnimationController:
    """Стан відтворення: кадри, поточний індекс, пауза/старт, швидкість (кадрів/с)."""

    def __init__(self, fps: float = 10.0):
        self.frames: List = []
        self.index = 0
        self.playing = False
        self.fps = fps

    def load(self, frames: Sequence) -> None:
        self.frames = list(frames)
        self.index = 0
        self.playing = False

    @property
    def count(self) -> int:
        return len(self.frames)

    @property
    def current(self) -> Optional[object]:
        return self.frames[self.index] if self.frames else None

    @property
    def delay_ms(self) -> int:
        return max(1, int(1000 / max(self.fps, 0.1)))

    def seek(self, i: int) -> None:
        if self.frames:
            self.index = min(max(int(i), 0), len(self.frames) - 1)

    def step(self, delta: int) -> None:
        self.playing = False
        self.seek(self.index + delta)

    def first(self) -> None:
        self.playing = False
        self.seek(0)

    def last(self) -> None:
        self.playing = False
        self.seek(len(self.frames) - 1)

    def play(self) -> None:
        if not self.frames:
            return
        if self.index >= len(self.frames) - 1:
            self.index = 0
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def advance(self) -> bool:
        """Один такт відтворення. Повертає True, якщо відтворення триває."""
        if not self.playing:
            return False
        if self.index < len(self.frames) - 1:
            self.index += 1
        if self.index >= len(self.frames) - 1:
            self.playing = False
        return self.playing
