"""Pipeline skeleton: one worker thread per camera.

A worker takes the newest frame from its RtspReader `processing_fps` times a
second, runs it through the processing stages and hands the result to the
debug sinks. Stages so far: detect (shared YOLO) and track (ByteTrack per
camera). Rules and alerts come next.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from cambox.config import Camera, SiteConfig
from cambox.debug import overlay
from cambox.debug.sinks import FfmpegSink, FileSink, StreamSink
from cambox.detect import Detector, Track, Tracker
from cambox.rules import Crossing, LineCounter, ZoneOccupancy
from cambox.stream.reader import RtspReader

log = logging.getLogger(__name__)


@dataclass
class DebugOptions:
    stream: bool = False  # --debug: publish to MediaMTX
    write: bool = False  # --debug-write: record mp4
    rtsp_base: str = "rtsp://localhost:8554/debug"
    out_dir: Path = Path("data/debug")

    @property
    def enabled(self) -> bool:
        return self.stream or self.write


class CameraWorker(threading.Thread):
    def __init__(
        self,
        camera: Camera,
        fps: float,
        detector: Detector,
        tracker: Tracker,
        debug: DebugOptions,
        stop: threading.Event,
    ) -> None:
        super().__init__(name=f"worker-{camera.id}", daemon=True)
        self.camera = camera
        self.fps = fps
        self.detector = detector
        self.tracker = tracker
        self.debug = debug
        self._stopping = stop
        self.reader = RtspReader(camera.id, camera.rtsp_url)
        self._sinks: list[FfmpegSink] = []
        self.tracks: list[Track] = []
        self.measured_fps = 0.0
        self.infer_ms = 0.0
        self.lines = [LineCounter(ln) for ln in camera.lines]
        self.zones = [ZoneOccupancy(z) for z in camera.zones]
        self.recent: list[
            tuple[float, Crossing]
        ] = []  # (monotonic time, event), for the debug picture

    def _open_sinks(self, height: int, width: int) -> None:
        if self.debug.stream:
            url = f"{self.debug.rtsp_base.rstrip('/')}/{self.camera.id}"
            self._sinks.append(StreamSink(url, width, height, self.fps))
            log.info("%s: debug stream at %s", self.camera.id, url)
        if self.debug.write:
            path = (
                self.debug.out_dir
                / f"{self.camera.id}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
            )
            self._sinks.append(FileSink(path, width, height, self.fps))
            log.info("%s: writing debug video to %s", self.camera.id, path)

    def _apply_geometry(self) -> None:
        """Update zone occupancy and line counters, log crossings."""
        now = time.monotonic()
        for zone in self.zones:
            zone.update(self.tracks, now)
            for new_id, dist, age, lost_id in zone.misses:
                log.debug(
                    "%s: %s: new #%d, nearest lost #%d at %.0f px, %.1f s ago",
                    self.camera.id,
                    zone.zone.name,
                    new_id,
                    lost_id,
                    dist,
                    age,
                )
            for old_id, new_id, seconds in zone.handovers:
                log.debug(
                    "%s: %s: #%d continues #%d (%.0f s)",
                    self.camera.id,
                    zone.zone.name,
                    new_id,
                    old_id,
                    seconds,
                )
            for stay in zone.finished:
                if stay.seconds >= 1.0:
                    log.info(
                        "%s: %s left %s after %.0f s (#%d)",
                        self.camera.id,
                        stay.label,
                        stay.zone,
                        stay.seconds,
                        stay.track_id,
                    )
        for counter in self.lines:
            for ev in counter.update(self.tracks):
                log.info(
                    "%s: %s %s #%d %s",
                    self.camera.id,
                    ev.line,
                    ev.direction,
                    ev.track_id,
                    ev.label,
                )
                self.recent.append((now, ev))
        self.recent = [(ts, ev) for ts, ev in self.recent if now - ts < 60]

    def _frame_info(self) -> overlay.FrameInfo:
        return overlay.FrameInfo(
            tracks=self.tracks,
            fps=self.measured_fps,
            infer_ms=self.infer_ms,
            line_counts={c.line.name: c.counts for c in self.lines},
            zone_counts={z.zone.name: len(z.inside) for z in self.zones},
            recent=self.recent,
            dwell=self._dwell_map(),
        )

    def _dwell_map(self) -> dict[int, list[tuple[str, float]]]:
        now = time.monotonic()
        out: dict[int, list[tuple[str, float]]] = {}
        for z in self.zones:
            for tid, seconds in z.dwells(now).items():
                out.setdefault(tid, []).append((z.zone.name, seconds))
        return out

    def run(self) -> None:
        self.reader.start()
        period = 1.0 / self.fps
        next_tick = time.monotonic()
        last_seq = -1
        processed = 0
        window_start = time.monotonic()
        try:
            while not self._stopping.is_set():
                seq, frame = self.reader.latest()
                if frame is not None:
                    if self.debug.enabled and not self._sinks:
                        self._open_sinks(*frame.shape[:2])
                    new_frame = seq != last_seq
                    last_seq = seq
                    if new_frame:
                        t0 = time.perf_counter()
                        detections = self.detector.detect(
                            frame, imgsz=self.camera.imgsz
                        )
                        self.tracks = self.tracker.update(detections)
                        self.infer_ms = (time.perf_counter() - t0) * 1000
                        self._apply_geometry()
                        # Next stages go here: rules -> alerts.
                        processed += 1
                    if self._sinks:
                        # Sinks get a frame every tick, also a repeated one when the
                        # camera stalls, so the encoder input stays at a constant rate.
                        out = overlay.draw(frame, self.camera, self._frame_info())
                        for sink in self._sinks:
                            sink.write(out)

                now = time.monotonic()
                if now - window_start >= 2.0:
                    self.measured_fps = processed / (now - window_start)
                    processed = 0
                    window_start = now

                next_tick += period
                if (
                    next_tick < now - 1.0
                ):  # fell far behind: skip ahead, do not catch up
                    next_tick = now
                self._stopping.wait(max(0.0, next_tick - now))
        finally:
            self.reader.stop()
            # Wait for the reader to leave cv2.read(); a daemon thread killed
            # inside FFmpeg at interpreter exit aborts the process.
            self.reader.join(timeout=5)
            for sink in self._sinks:
                sink.close()
            log.info("%s: stopped", self.camera.id)


def run(
    site: SiteConfig,
    camera_ids: list[str] | None,
    debug: DebugOptions,
    fps: float | None = None,
) -> int:
    cameras = site.cameras
    if camera_ids:
        unknown = set(camera_ids) - {c.id for c in cameras}
        if unknown:
            log.error("unknown camera id(s): %s", ", ".join(sorted(unknown)))
            return 2
        cameras = [c for c in cameras if c.id in camera_ids]

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    detector = Detector(site.detector)
    for size in {c.imgsz or site.detector.imgsz for c in cameras}:
        detector.warmup(size)
    workers = [
        CameraWorker(
            c,
            fps or site.processing_fps,
            detector,
            Tracker(site.tracker, detector.names),
            debug,
            stop,
        )
        for c in cameras
    ]
    log.info(
        "%s: starting %d camera(s) at %g fps",
        site.site_name,
        len(workers),
        fps or site.processing_fps,
    )

    for w in workers:
        w.start()

    while not stop.is_set():
        stop.wait(1.0)

    log.info("stopping")

    for w in workers:
        w.join(timeout=15)

    return 0
