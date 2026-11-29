"""Zone membership and dwell time.

A track is inside a zone when its anchor point (bottom centre of the box) is
inside the polygon and its kind (person or vehicle) is one the zone watches. The dwell timer of a track starts when it is first seen
inside and keeps running while it stays; a short absence (detector
drop-out, a step over the border and back) of up to `grace` seconds does
not reset it, a longer one does. Dwell rules (R2, R4, R5 of the brief)
compare this timer with their threshold.

Trackers lose people behind parked cars and give them a new id when they
reappear. To keep the timer honest, a lost track is remembered for
`handover_seconds`; a new track of the same kind that appears within
`handover_px` of where it vanished inherits its start time. Only when nobody
takes over is the stay reported as finished: a `Stay` record with its length
is kept in `finished` for one update, so that stays can be logged and
thresholds chosen from real numbers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from cambox.config import Zone
from cambox.detect import Track, kind_of


@dataclass(frozen=True)
class Stay:
    """A finished stay: the track was inside the zone from `start` to `end`."""

    zone: str
    track_id: int
    label: str
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class _Lost:
    """A stay whose track disappeared; waits for a successor or for the Stay to be reported."""

    track_id: int
    label: str
    anchor: tuple[int, int]
    since: float
    last_seen: float


class ZoneOccupancy:
    def __init__(self, zone: Zone, grace: float | None = None) -> None:
        self.zone = zone
        self.grace = zone.grace_seconds if grace is None else grace
        self.handover_seconds = zone.handover_seconds
        self.handover_px = zone.handover_px
        self._lost: list[_Lost] = []
        # Diagnostics of the last update: (old id, new id, seconds) for timers
        # handed over, (new id, dist px, age s, nearest lost id) for new tracks
        # that found no lost track to continue.
        self.handovers: list[tuple[int, int, float]] = []
        self.misses: list[tuple[int, float, float, int]] = []
        self._contour = np.array(zone.polygon, dtype=np.int32).reshape(-1, 1, 2)
        self.inside: list[Track] = []
        self._since: dict[int, float] = {}  # track id -> when the current stay began
        self._last_seen: dict[int, float] = {}  # track id -> last time it was inside
        self._label: dict[int, str] = {}
        self._anchor: dict[int, tuple[int, int]] = {}
        self.finished: list[Stay] = []  # stays that ended in the last update

    def contains(self, point: tuple[int, int]) -> bool:
        return (
            cv2.pointPolygonTest(
                self._contour, (float(point[0]), float(point[1])), False
            )
            >= 0
        )

    def update(self, tracks: list[Track], now: float | None = None) -> list[Track]:
        now = time.monotonic() if now is None else now
        self.inside = [
            t for t in tracks if t.kind in self.zone.watch and self.contains(t.anchor)
        ]
        self.handovers = []
        self.misses = []
        for t in self.inside:
            if t.id not in self._since:
                self._since[t.id] = self._adopt(t, now)
            self._last_seen[t.id] = now
            self._label[t.id] = t.label
            self._anchor[t.id] = t.anchor
        # Tracks missing for longer than grace: park them in the lost list.
        for tid in [
            tid for tid, seen in self._last_seen.items() if now - seen > self.grace
        ]:
            self._lost.append(
                _Lost(
                    tid,
                    self._label[tid],
                    self._anchor[tid],
                    self._since[tid],
                    self._last_seen[tid],
                )
            )
            del (
                self._since[tid],
                self._last_seen[tid],
                self._label[tid],
                self._anchor[tid],
            )
        # Lost tracks nobody took over within the handover window: stay is finished.
        self.finished = []
        keep = []
        for lost in self._lost:
            if now - lost.last_seen > self.handover_seconds:
                self.finished.append(
                    Stay(
                        self.zone.name,
                        lost.track_id,
                        lost.label,
                        lost.since,
                        lost.last_seen,
                    )
                )
            else:
                keep.append(lost)
        self._lost = keep
        return self.inside

    def _adopt(self, t: Track, now: float) -> float:
        """Start time for a new track: inherited from a recently lost track of the
        same kind nearby, otherwise now."""
        best = None
        for lost in self._lost:
            if (
                kind_of(lost.label) != t.kind
                or now - lost.last_seen > self.handover_seconds
            ):
                continue
            dist = math.hypot(
                t.anchor[0] - lost.anchor[0], t.anchor[1] - lost.anchor[1]
            )
            if dist <= self.handover_px and (best is None or dist < best[0]):
                best = (dist, lost)
        if best is None:
            if self._lost:
                self.misses.append((t.id, *self._nearest_lost(t, now)))
            return now
        lost = best[1]
        self._lost.remove(lost)
        self.handovers.append((lost.track_id, t.id, now - lost.since))
        return lost.since

    def _nearest_lost(self, t: Track, now: float) -> tuple[float, float, int]:
        """(distance px, seconds since lost, id) of the lost track closest to t."""
        return min(
            (
                math.hypot(t.anchor[0] - lo.anchor[0], t.anchor[1] - lo.anchor[1]),
                now - lo.last_seen,
                lo.track_id,
            )
            for lo in self._lost
        )

    def dwell(self, track_id: int, now: float | None = None) -> float:
        """Seconds the track has been inside, 0 if it is not."""
        now = time.monotonic() if now is None else now
        since = self._since.get(track_id)
        return 0.0 if since is None else now - since

    def dwells(self, now: float | None = None) -> dict[int, float]:
        now = time.monotonic() if now is None else now
        return {t.id: now - self._since[t.id] for t in self.inside}
