"""Line crossing detection.

A crossing is registered when the segment between a track's previous and
current anchor point intersects the line segment. Testing segment against
segment (not against the infinite line) is what makes a deliberately short
line ignore traffic passing beyond its ends. The direction is "forward" when
the movement goes to the left-hand side of a->b, which is the arrow the zone
editor draws, and gets the line's `forward` label (for example "in").

Only the kinds in `line.watch` are looked at. A track that crosses again
within `line.cooldown_seconds` is ignored: a vehicle stopping on the line
makes its box jitter across it several times a second.

A track that disappears and comes back after more than `max_gap` frames
(1.5 s at 10 fps) is treated as new, so a tracker re-association across a
long gap cannot create a crossing out of thin air, while short detection
drop-outs on a weakly detected vehicle do not lose the crossing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from cambox.config import Line
from cambox.detect import Track

Point = tuple[float, float]


@dataclass(frozen=True)
class Crossing:
    line: str
    direction: str  # the line's forward or backward label
    track_id: int
    label: str  # object class
    frame: int
    t: float = 0.0  # pipeline clock: stream seconds in a replay, monotonic time live


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if segment p1-p2 properly crosses segment q1-q2 (touching counts)."""
    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0) or d1 == 0 or d2 == 0) and (
        (d3 > 0) != (d4 > 0) or d3 == 0 or d4 == 0
    ):
        # Collinear overlaps are counted as well, which is fine for our use.
        return not (d1 == 0 and d2 == 0 and d3 == 0 and d4 == 0) or _collinear_overlap(
            p1, p2, q1, q2
        )
    return False


def _collinear_overlap(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    return max(min(p1[0], p2[0]), min(q1[0], q2[0])) <= min(
        max(p1[0], p2[0]), max(q1[0], q2[0])
    ) and max(min(p1[1], p2[1]), min(q1[1], q2[1])) <= min(
        max(p1[1], p2[1]), max(q1[1], q2[1])
    )


class LineCounter:
    def __init__(self, line: Line, max_gap: int = 15) -> None:
        self.line = line
        self.max_gap = max_gap
        self.counts: dict[str, int] = {line.forward: 0, line.backward: 0}
        self._last: dict[int, tuple[Point, int]] = {}  # track id -> (anchor, frame)
        self._last_crossing: dict[int, float] = {}  # track id -> pipeline time
        self._frame = 0
        dx, dy = line.b[0] - line.a[0], line.b[1] - line.a[1]
        self._normal = (dy, -dx)  # left-hand side of a->b, same as the editor arrow

    def update(self, tracks: list[Track], now: float | None = None) -> list[Crossing]:
        now_t = time.monotonic() if now is None else now
        self._frame += 1
        events: list[Crossing] = []
        seen: set[int] = set()
        for t in tracks:
            if t.kind not in self.line.watch:
                continue
            seen.add(t.id)
            now = (float(t.anchor[0]), float(t.anchor[1]))
            prev = self._last.get(t.id)
            self._last[t.id] = (now, self._frame)
            if prev is None or self._frame - prev[1] > self.max_gap:
                continue
            if prev[0] == now or not segments_intersect(
                prev[0], now, self.line.a, self.line.b
            ):
                continue
            last = self._last_crossing.get(t.id)
            if last is not None and now_t - last < self.line.cooldown_seconds:
                continue  # jitter back and forth over the line, counted once
            self._last_crossing[t.id] = now_t
            move = (now[0] - prev[0][0], now[1] - prev[0][1])
            forward = move[0] * self._normal[0] + move[1] * self._normal[1] > 0
            direction = self.line.forward if forward else self.line.backward
            self.counts[direction] += 1
            events.append(
                Crossing(self.line.name, direction, t.id, t.label, self._frame, now_t)
            )
        # Forget tracks that have been gone for a while.
        stale = [
            tid
            for tid, (_, f) in self._last.items()
            if tid not in seen and self._frame - f > self.max_gap
        ]
        for tid in stale:
            del self._last[tid]
            self._last_crossing.pop(tid, None)
        return events
