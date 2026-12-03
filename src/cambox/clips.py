"""Alert clips: a few seconds before and after each alert as an mp4.

`ClipRecorder` keeps the last `pre_seconds` of a camera's processed frames
(downscaled to `max_width`, together with the tracks of each frame) in a
ring buffer. When an alert arrives it copies the buffered frames into a
pending clip, keeps adding frames until `post_seconds` after the alert, then
encodes the clip with the rule's zone and the triggering box drawn on it,
prunes old clips (`keep_days`, `max_gb`) and hands the file to `on_clip`.
Encoding goes through ffmpeg like the debug video; 50 frames at 720p take
well under a second.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cambox.config import Camera, Clips, Zone
from cambox.debug import overlay
from cambox.debug.sinks import FileSink
from cambox.detect import Track
from cambox.rules import Alert

log = logging.getLogger(__name__)


@dataclass
class _Frame:
    t: float
    image: np.ndarray  # downscaled BGR
    tracks: list[Track]  # in full-frame pixels


@dataclass
class _Pending:
    alert: Alert
    frames: list[_Frame] = field(default_factory=list)


class ClipRecorder:
    def __init__(
        self,
        camera: Camera,
        cfg: Clips,
        fps: float,
        stamp: Callable[[float], str],
        on_clip: Callable[[Alert, Path], None] | None = None,
    ) -> None:
        self.camera = camera
        self.cfg = cfg
        self.fps = fps
        self.stamp = stamp  # pipeline time -> file name stamp
        self.on_clip = on_clip
        self.dir = Path(cfg.dir) / camera.id
        self._buffer: deque[_Frame] = deque()
        self._pending: list[_Pending] = []
        self._scale = 1.0

    def push(self, t: float, frame: np.ndarray, tracks: list[Track]) -> None:
        h, w = frame.shape[:2]
        if w > self.cfg.max_width:
            self._scale = self.cfg.max_width / w
            frame = cv2.resize(
                frame,
                (self.cfg.max_width, round(h * self._scale)),
                interpolation=cv2.INTER_AREA,
            )
        item = _Frame(t, frame, list(tracks))
        self._buffer.append(item)
        while self._buffer and t - self._buffer[0].t > self.cfg.pre_seconds:
            self._buffer.popleft()
        for p in self._pending:
            p.frames.append(item)
        done = [p for p in self._pending if t >= p.alert.t + self.cfg.post_seconds]
        for p in done:
            self._pending.remove(p)
            self._finish(p)

    def trigger(self, alert: Alert) -> None:
        pending = _Pending(alert, [f for f in self._buffer if f.t <= alert.t])
        self._pending.append(pending)

    def flush(self) -> None:
        """Finish pending clips with the frames at hand (end of a replay)."""
        for p in self._pending:
            self._finish(p)
        self._pending = []

    def _finish(self, pending: _Pending) -> None:
        if not pending.frames:
            return
        alert = pending.alert
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{self.stamp(alert.t)}_{alert.rule}.mp4"
        zone = next((z for z in self.camera.zones if z.name == alert.zone), None)
        zone = _scaled_zone(zone, self._scale) if zone else None
        h, w = pending.frames[0].image.shape[:2]
        t0 = time.perf_counter()
        sink = FileSink(path, w, h, self.fps)
        try:
            for f in pending.frames:
                img = f.image.copy()
                if zone is not None:
                    overlay.draw_zone(img, zone, color=overlay.ALERT, fill=False)
                shown = [
                    _scaled_track(t, self._scale)
                    for t in f.tracks
                    if alert.track_id is None or t.id == alert.track_id
                ]
                flash = {} if alert.track_id is None else {alert.track_id: alert.rule}
                overlay.draw_tracks(img, shown, flash)
                sink.write(img)
        finally:
            sink.close()
        log.info(
            "%s: clip %s (%d frames, %.0f ms)",
            self.camera.id,
            path,
            len(pending.frames),
            (time.perf_counter() - t0) * 1000,
        )
        prune_clips(Path(self.cfg.dir), self.cfg.keep_days, self.cfg.max_gb * 1e9)
        if self.on_clip is not None:
            self.on_clip(alert, path)


def _scaled_zone(zone: Zone, s: float) -> Zone:
    pts = [(round(x * s), round(y * s)) for x, y in zone.polygon]
    return zone.model_copy(update={"polygon": pts})


def _scaled_track(t: Track, s: float) -> Track:
    x1, y1, x2, y2 = t.xyxy
    return Track(
        t.id,
        t.label,
        t.conf,
        (int(x1 * s), int(y1 * s), int(x2 * s), int(y2 * s)),
    )


def prune_clips(root: Path, keep_days: float, max_bytes: float) -> int:
    """Delete clips older than `keep_days`, then the oldest until the total is
    under `max_bytes`. Returns the number of files removed."""
    files = sorted(root.glob("*/*.mp4"), key=lambda p: p.stat().st_mtime)
    removed = 0
    cutoff = time.time() - keep_days * 86400
    total = sum(p.stat().st_size for p in files)
    for p in files:
        st = p.stat()
        if st.st_mtime < cutoff or total > max_bytes:
            p.unlink()
            total -= st.st_size
            removed += 1
    if removed:
        log.info("pruned %d old clip(s) from %s", removed, root)
    return removed
