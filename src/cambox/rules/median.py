"""A median over the last few seconds of a signal.

Headcounts flicker: the detector drops a person for a frame, a box splits
in two. Every place that turns per-frame counts or scores into a steady
value uses this: the crowd rules (`Rule.smooth_seconds`), the per-zone
headcount kept for the history and the summary, and the face scores behind
`facing_camera`.
"""

from __future__ import annotations

import statistics
from collections import deque


class RollingMedian:
    def __init__(self, window: float) -> None:
        self.window = window
        self._values: deque[tuple[float, float]] = deque()

    def push(self, now: float, value: float) -> float:
        """Add a value at time `now`, drop what is older than the window and
        return the median of what is left."""
        self._values.append((now, value))
        self.trim(now)
        return statistics.median(v for _, v in self._values)

    def trim(self, now: float) -> None:
        while self._values and now - self._values[0][0] > self.window:
            self._values.popleft()

    def median(self) -> float | None:
        """The median of the values still in the window, None if empty."""
        if not self._values:
            return None
        return statistics.median(v for _, v in self._values)

    def clear(self) -> None:
        self._values.clear()
