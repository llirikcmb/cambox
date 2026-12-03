"""Zone membership and dwell time.

A track is inside a zone when its anchor point is inside the polygon and its
kind (person or vehicle) is one the zone watches. The anchor is the bottom
centre of the box (feet, wheels) unless the zone says `anchor: centre`, for
views where the feet are hidden behind a counter; there boxes narrower than
`min_width` or lower than `min_height` are people further away, seen through
the zone, and are not inside either. The dwell timer of a track starts when it is first seen
inside and keeps running while it stays; a short absence (detector
drop-out, a step over the border and back) of up to `grace` seconds does
not reset it, a longer one does. Dwell rules (R2, R4 of the brief)
compare this timer with their threshold.

Trackers lose people behind parked cars and give them a new id when they
reappear. To keep the timer honest, a lost track is remembered for
`handover_seconds`; a new track of the same kind that appears within
`handover_px` of where it vanished inherits its start time. Only when nobody
takes over is the stay reported as finished: a `Stay` record with its length
is kept in `finished` for one update, so that stays can be logged and
thresholds chosen from real numbers.

With `max_dwell_seconds` a track that has been inside for longer stops
counting (someone seated right behind a queue), while its timer keeps
running, so that it does not return as a newcomer after a detector drop-out.

With `facing_camera` only tracks whose face is turned to the camera count.
`FaceMemory` turns the per-frame face scores of the pose model into a
steady yes or no per track: the median score over the last few seconds
against a threshold, so a customer who looks down at the counter for a
moment stays in, and someone seated with their back to the camera stays
out.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from cambox.config import Zone
from cambox.detect import Track, kind_of
from cambox.rules.median import RollingMedian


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


FACE_THRESHOLD = 0.5  # median face score at which a track counts as facing
FACE_WINDOW = 3.0  # seconds of scores behind that median
HEADCOUNT_WINDOW = 3.0  # seconds behind the smoothed headcount of a zone


class FaceMemory:
    """Per track: is the face turned to the camera, smoothed over time."""

    def __init__(
        self, threshold: float = FACE_THRESHOLD, window: float = FACE_WINDOW
    ) -> None:
        self.threshold = threshold
        self.window = window
        self._scores: dict[int, RollingMedian] = {}

    def update(self, scores: dict[int, float], now: float) -> set[int]:
        """Take this frame's scores (tracks the pose model did not match
        keep their history) and return the ids now counted as facing."""
        for tid, score in scores.items():
            self._scores.setdefault(tid, RollingMedian(self.window)).push(now, score)
        facing: set[int] = set()
        for tid, hist in list(self._scores.items()):
            hist.trim(now)
            median = hist.median()
            if median is None:
                del self._scores[tid]
            elif median >= self.threshold:
                facing.add(tid)
        return facing


class Headcounts:
    """Smoothed headcount per zone, for the history and the summary.

    Per zone: the median of the raw count over `window` seconds (the same
    smoothing the crowd rules use), the smoothed values since the last
    `take` (one history row per minute: peak and mean) and the day's peak
    with the time it was reached, which the replay summary prints.
    """

    def __init__(self, window: float = HEADCOUNT_WINDOW) -> None:
        self.window = window
        self._median: dict[str, RollingMedian] = {}
        self._pending: dict[str, list[int]] = {}
        self.peaks: dict[str, tuple[int, float]] = {}  # zone -> (count, t)

    def update(self, zone: str, count: int, now: float) -> int:
        n = int(
            self._median.setdefault(zone, RollingMedian(self.window)).push(now, count)
        )
        self._pending.setdefault(zone, []).append(n)
        if n > self.peaks.get(zone, (0, 0.0))[0]:
            self.peaks[zone] = (n, now)
        return n

    def take(self) -> dict[str, tuple[int, float]]:
        """Per zone, (peak, mean) of the smoothed headcount since the last call."""
        out = {z: (max(c), sum(c) / len(c)) for z, c in self._pending.items() if c}
        self._pending = {}
        return out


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

    def point(self, t: Track) -> tuple[int, int]:
        """The anchor point of a track for this zone."""
        if self.zone.anchor == "centre":
            x1, y1, x2, y2 = t.xyxy
            return (x1 + x2) // 2, (y1 + y2) // 2
        return t.anchor

    def _candidate(self, t: Track, facing: set[int] | None = None) -> bool:
        if t.kind not in self.zone.watch:
            return False
        if self.zone.facing_camera and facing is not None and t.id not in facing:
            return False
        x1, y1, x2, y2 = t.xyxy
        if x2 - x1 < self.zone.min_width or y2 - y1 < self.zone.min_height:
            return False
        return self.contains(self.point(t))

    def contains(self, point: tuple[int, int]) -> bool:
        return (
            cv2.pointPolygonTest(
                self._contour, (float(point[0]), float(point[1])), False
            )
            >= 0
        )

    def update(
        self,
        tracks: list[Track],
        now: float | None = None,
        facing: set[int] | None = None,
    ) -> list[Track]:
        """`facing`: ids whose face is turned to the camera (FaceMemory);
        only zones with `facing_camera` look at it."""
        now = time.monotonic() if now is None else now
        candidates = [t for t in tracks if self._candidate(t, facing)]
        self.handovers = []
        self.misses = []
        for t in candidates:
            if t.id not in self._since:
                self._since[t.id] = self._adopt(t, now)
            self._last_seen[t.id] = now
            self._label[t.id] = t.label
            self._anchor[t.id] = self.point(t)
        limit = self.zone.max_dwell_seconds
        self.inside = [
            t for t in candidates if limit is None or now - self._since[t.id] <= limit
        ]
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
            p = self.point(t)
            dist = math.hypot(p[0] - lost.anchor[0], p[1] - lost.anchor[1])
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
        p = self.point(t)
        return min(
            (
                math.hypot(p[0] - lo.anchor[0], p[1] - lo.anchor[1]),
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
