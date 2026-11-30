"""The processing pipeline and the two ways to drive it.

`Pipeline` holds everything that happens to one camera's frames: detect
(one shared detector), track (one tracker per camera), zone occupancy and line
crossings, event logging and the debug picture. It knows nothing about where
frames come from or what time it is; every call gets the frame and the
pipeline clock `t`.

`CameraWorker` drives a pipeline from a live RTSP camera: one thread per
camera, newest frame `processing_fps` times a second, `t` is monotonic time.

`replay` drives a pipeline from a video file: every n-th frame, `t` is the
position in the file, as fast as the GPU allows. Same code path, repeatable
results, used for tuning thresholds and for the acceptance tests.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from cambox.clips import ClipRecorder
from cambox.config import Alerting, Camera, SiteConfig
from cambox.debug import overlay
from cambox.debug.sinks import FfmpegSink, FileSink, StreamSink
from cambox.detect import Detector, Track, Tracker, make_detector, make_tracker
from cambox.events import EventLog, Summary, fmt_clock
from cambox.notify import TelegramNotifier
from cambox.report import ReportScheduler
from cambox.rules import Alert, Crossing, LineCounter, ZoneOccupancy, ZoneRule
from cambox.store import Store
from cambox.stream.reader import FileReader, RtspReader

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


class Pipeline:
    def __init__(
        self,
        camera: Camera,
        detector: Detector,
        tracker: Tracker,
        events: EventLog,
        summary: Summary | None = None,
        alerting: Alerting | None = None,
        clips: ClipRecorder | None = None,
    ) -> None:
        alerting = alerting or Alerting()
        self.camera = camera
        self.clips = clips
        self.detector = detector
        self.tracker = tracker
        self.events = events
        self.summary = summary
        self.lines = [LineCounter(ln) for ln in camera.lines]
        self.zones = [ZoneOccupancy(z) for z in camera.zones]
        by_name = {z.zone.name: z for z in self.zones}
        self.rules = [
            ZoneRule(r, camera.id, by_name[r.zone], alerting) for r in camera.rules
        ]
        self.tracks: list[Track] = []
        self.infer_ms = 0.0
        # (t, event) lists for the debug picture, kept for a minute.
        self.recent: list[tuple[float, Crossing]] = []
        self.alerts: list[tuple[float, Alert]] = []
        self._seen: dict[int, tuple[float, float]] = {}  # track id -> first, last t

    def process(self, frame, t: float) -> None:
        """Run one new frame taken at pipeline time `t` through all stages."""
        t0 = time.perf_counter()
        detections = self.detector.detect(frame, imgsz=self.camera.imgsz)
        self.tracks = self.tracker.update(detections)
        self.infer_ms = (time.perf_counter() - t0) * 1000
        cam = self.camera.id
        if self.clips is not None:
            self.clips.push(t, frame, self.tracks)
        for tr in self.tracks:
            first = self._seen.get(tr.id, (t, t))[0]
            self._seen[tr.id] = (first, t)
        self._seen = {k: v for k, v in self._seen.items() if t - v[1] < 60}
        for zone in self.zones:
            zone.update(self.tracks, t)
            for new_id, dist, age, lost_id in zone.misses:
                log.debug(
                    "%s: %s: new #%d, nearest lost #%d at %.0f px, %.1f s ago",
                    cam,
                    zone.zone.name,
                    new_id,
                    lost_id,
                    dist,
                    age,
                )
            for old_id, new_id, seconds in zone.handovers:
                log.debug(
                    "%s: %s: #%d continues #%d (%.0f s)",
                    cam,
                    zone.zone.name,
                    new_id,
                    old_id,
                    seconds,
                )
            for stay in zone.finished:
                if stay.seconds >= 1.0:
                    log.info(
                        "%s: %s left %s after %.0f s (#%d)",
                        cam,
                        stay.label,
                        stay.zone,
                        stay.seconds,
                        stay.track_id,
                    )
                    self.events.stay(cam, stay)
                    if self.summary is not None:
                        self.summary.stays.append(stay)
        for counter in self.lines:
            for ev in counter.update(self.tracks, t):
                log.info(
                    "%s: %s %s #%d %s",
                    cam,
                    ev.line,
                    ev.direction,
                    ev.track_id,
                    ev.label,
                )
                self.events.crossing(cam, ev)
                if self.summary is not None:
                    self.summary.crossings.append(ev)
                self.recent.append((t, ev))
        self.recent = [(ts, ev) for ts, ev in self.recent if t - ts < 60]
        for rule in self.rules:
            for alert in rule.update(t, self.age):
                log.info("%s: ALERT %s: %s", cam, alert.rule, alert.text)
                self.events.alert(cam, alert)
                if self.summary is not None:
                    self.summary.alerts.append(alert)
                self.alerts.append((t, alert))
                if self.clips is not None:
                    self.clips.trigger(alert)
        self.alerts = [(ts, a) for ts, a in self.alerts if t - ts < 60]

    def age(self, track_id: int) -> float:
        """Seconds since the track was first seen, 0 for unknown ids."""
        seen = self._seen.get(track_id)
        return 0.0 if seen is None else seen[1] - seen[0]

    def frame_info(
        self, t: float, fps: float, fmt, clock_label: str
    ) -> overlay.FrameInfo:
        dwell: dict[int, list[tuple[str, float]]] = {}
        for z in self.zones:
            for tid, seconds in z.dwells(t).items():
                dwell.setdefault(tid, []).append((z.zone.name, seconds))
        return overlay.FrameInfo(
            tracks=self.tracks,
            fps=fps,
            infer_ms=self.infer_ms,
            line_counts={c.line.name: c.counts for c in self.lines},
            zone_counts={z.zone.name: len(z.inside) for z in self.zones},
            recent=self.recent,
            alerts=self.alerts,
            active_zones={r.cfg.zone for r in self.rules if r.active},
            dwell=dwell,
            now=t,
            fmt=fmt,
            clock_label=clock_label,
        )


def clip_recorder(
    site: SiteConfig,
    camera: Camera,
    fps: float,
    wall: Callable[[float], datetime],
    notifier: TelegramNotifier | None,
) -> ClipRecorder:
    """A recorder whose finished clips go to Telegram with the brief's caption:
    rule text, camera, local time."""

    def on_clip(alert: Alert, path: Path) -> None:
        if notifier is None:
            return
        when = wall(alert.t).strftime("%H:%M:%S")
        notifier.send(f"{alert.text}\n{camera.id}, {when}", path)

    return ClipRecorder(
        camera, site.clips, fps, lambda t: wall(t).strftime("%Y%m%d-%H%M%S"), on_clip
    )


def _live_wall(t: float) -> datetime:
    """Monotonic pipeline time -> local datetime."""
    return datetime.now() - timedelta(seconds=time.monotonic() - t)


class CameraWorker(threading.Thread):
    def __init__(
        self,
        pipeline: Pipeline,
        fps: float,
        debug: DebugOptions,
        stop: threading.Event,
        store: Store | None = None,
    ) -> None:
        super().__init__(name=f"worker-{pipeline.camera.id}", daemon=True)
        self.pipeline = pipeline
        self.camera = pipeline.camera
        self.fps = fps
        self.debug = debug
        self._stopping = stop
        self.store = store
        self.reader = RtspReader(self.camera.id, self.camera.rtsp_url)
        self._sinks: list[FfmpegSink] = []
        self.measured_fps = 0.0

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

    @staticmethod
    def _wall(t: float) -> str:
        """Monotonic pipeline time -> wall clock HH:MM:SS."""
        return time.strftime(
            "%H:%M:%S", time.localtime(time.time() - (time.monotonic() - t))
        )

    def run(self) -> None:
        self.reader.start()
        period = 1.0 / self.fps
        next_tick = time.monotonic()
        last_seq = -1
        processed = 0
        window_start = time.monotonic()
        last_sample = window_start
        try:
            while not self._stopping.is_set():
                seq, frame = self.reader.latest()
                now = time.monotonic()
                if frame is not None:
                    if self.debug.enabled and not self._sinks:
                        self._open_sinks(*frame.shape[:2])
                    if seq != last_seq:
                        last_seq = seq
                        self.pipeline.process(frame, now)
                        processed += 1
                    if self._sinks:
                        # Sinks get a frame every tick, also a repeated one when the
                        # camera stalls, so the encoder input stays at a constant rate.
                        info = self.pipeline.frame_info(
                            now, self.measured_fps, self._wall, ""
                        )
                        out = overlay.draw(frame, self.camera, info)
                        for sink in self._sinks:
                            sink.write(out)

                if now - window_start >= 2.0:
                    self.measured_fps = processed / (now - window_start)
                    processed = 0
                    window_start = now
                if self.store is not None and now - last_sample >= 60.0:
                    # One row per minute: the daily summary derives running
                    # time, offline minutes and average fps from these.
                    self.store.sample(self.camera.id, self.measured_fps)
                    last_sample = now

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
    events_path: Path | None = None,
    telegram: bool = True,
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

    detector = make_detector(site.detector)
    for size in {c.imgsz or site.detector.imgsz for c in cameras}:
        detector.warmup(size)
    store = Store(site.db)
    events = EventLog(events_path, wall_clock=True, store=store)
    rate = fps or site.processing_fps
    notifier = TelegramNotifier.from_env(site.telegram) if telegram else None
    report = ReportScheduler(
        store,
        site,
        notifier.send
        if notifier
        else lambda text: log.info("daily summary:\n%s", text),
    )
    workers = [
        CameraWorker(
            Pipeline(
                c,
                detector,
                make_tracker(site.tracker, detector.names),
                events,
                alerting=site.alerting,
                clips=clip_recorder(site, c, rate, _live_wall, notifier),
            ),
            rate,
            debug,
            stop,
            store,
        )
        for c in cameras
    ]
    log.info("%s: starting %d camera(s) at %g fps", site.site_name, len(workers), rate)
    for w in workers:
        w.start()
    report.start()
    while not stop.is_set():
        stop.wait(1.0)
    log.info("stopping")
    report.stop()
    for w in workers:
        w.join(timeout=15)
    events.close()
    if notifier is not None:
        notifier.close()
    store.close()
    return 0


def replay(
    site: SiteConfig,
    camera_id: str,
    path: Path,
    fps: float | None = None,
    debug_write: bool = False,
    debug_dir: Path = Path("data/debug"),
    events_path: Path | None = None,
    telegram: bool = False,
) -> int:
    """Process one video file as camera `camera_id`; print a summary at the end.

    Clips are written as in a live run; with `telegram` they are also sent,
    which is the easiest way to try the bot. Clip time stamps count from the
    start of the file."""
    camera = site.camera(camera_id)
    reader = FileReader(str(path), fps or site.processing_fps)
    detector = make_detector(site.detector)
    detector.warmup(camera.imgsz or site.detector.imgsz)
    summary = Summary()
    events = EventLog(events_path)
    notifier = TelegramNotifier.from_env(site.telegram) if telegram else None

    def wall(t: float) -> datetime:
        return datetime(2000, 1, 1) + timedelta(seconds=t)

    clips = ClipRecorder(
        camera,
        site.clips,
        reader.fps,
        lambda t: f"replay-{fmt_clock(t).replace(':', 'm')[:-2]}s",
        clip_recorder(site, camera, reader.fps, wall, notifier).on_clip,
    )
    pipeline = Pipeline(
        camera,
        detector,
        make_tracker(site.tracker, detector.names),
        events,
        summary,
        alerting=site.alerting,
        clips=clips,
    )
    sink: FileSink | None = None
    log.info(
        "replay %s as %s: %.0f s of video, every %d-th frame (%.1f fps)",
        path,
        camera_id,
        reader.duration,
        reader.step,
        reader.fps,
    )
    started = time.monotonic()
    frames = 0
    next_report = 60.0
    try:
        for t, frame in reader:
            pipeline.process(frame, t)
            frames += 1
            if debug_write:
                if sink is None:
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    out_path = debug_dir / f"{camera_id}_{path.stem}_replay.mp4"
                    sink = FileSink(
                        out_path, frame.shape[1], frame.shape[0], reader.fps
                    )
                    log.info("writing debug video to %s", out_path)
                info = pipeline.frame_info(t, reader.fps, fmt_clock, fmt_clock(t))
                sink.write(overlay.draw(frame, camera, info))
            if t >= next_report:
                log.info("%s processed", fmt_clock(t))
                next_report += 60.0
    finally:
        clips.flush()
        if sink is not None:
            sink.close()
        events.close()
        if notifier is not None:
            notifier.close(timeout=120)
    elapsed = time.monotonic() - started
    speed = reader.duration / elapsed if elapsed > 0 else 0
    print(
        f"replay {camera_id}: {path}, {reader.duration:.0f} s of video in {elapsed:.0f} s ({speed:.1f}x), {frames} frames"
    )
    print(summary.report())
    if events_path is not None:
        print(f"events written to {events_path}")
    return 0
