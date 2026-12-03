"""The processing pipeline and the two ways to drive it.

`Pipeline` holds everything that happens to one camera's frames: detect
(one shared detector), track (one tracker per camera), the face scorer for
zones that count only people facing the camera, zone occupancy and line
crossings, headcounts, event logging and the debug picture. It knows nothing about where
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
from datetime import time as dt_time
from pathlib import Path

import cv2
import numpy as np

from cambox.clips import ClipRecorder
from cambox.config import Alerting, Camera, SiteConfig
from cambox.debug import overlay
from cambox.debug.sinks import FfmpegSink, FileSink, StreamSink
from cambox.detect import (
    Detector,
    FaceScorer,
    Track,
    Tracker,
    make_detector,
    make_faces,
    make_tracker,
)
from cambox.events import EventLog, Summary, fmt_clock
from cambox.health import HealthEvent, OfflineWatch, ViewCheck, side_by_side
from cambox.memprof import MemLog
from cambox.notify import TelegramNotifier
from cambox.report import ReportScheduler
from cambox.rules import (
    Alert,
    Crossing,
    FaceMemory,
    Headcounts,
    LineCounter,
    ZoneOccupancy,
    ZoneRule,
)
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
        view: ViewCheck | None = None,
        on_health: Callable[[HealthEvent, np.ndarray | None], None] | None = None,
        wall: Callable[[float], datetime] | None = None,
        faces: FaceScorer | None = None,
    ) -> None:
        """`wall` maps pipeline time to the local clock; rules with a
        `schedule` need it and are always on without it. `faces` is needed
        by zones with `facing_camera` and ignored by the others."""
        alerting = alerting or Alerting()
        self.camera = camera
        self.clips = clips
        self.view = view
        self.wall = wall
        self.on_health = on_health
        self.detector = detector
        self.tracker = tracker
        self.events = events
        self.summary = summary
        self.lines = [LineCounter(ln) for ln in camera.lines]
        self.zones = [ZoneOccupancy(z) for z in camera.zones]
        needs_faces = any(z.facing_camera for z in camera.zones)
        self.faces = faces if needs_faces else None
        if needs_faces and faces is None:
            log.warning(
                "%s: a zone asks for facing_camera but no face scorer is set; "
                "everybody counts",
                camera.id,
            )
        self._face_memory = FaceMemory()
        self.facing: set[int] | None = None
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
        # Smoothed headcount per zone; the worker takes a row per minute from
        # it, the summary shows its peaks.
        self.headcounts = Headcounts()
        if summary is not None:
            summary.peaks = self.headcounts.peaks

    def process(self, frame, t: float) -> None:
        """Run one new frame taken at pipeline time `t` through all stages."""
        t0 = time.perf_counter()
        detections = self.detector.detect(frame, imgsz=self.camera.imgsz)
        self.tracks = self.tracker.update(detections)
        self.infer_ms = (time.perf_counter() - t0) * 1000
        cam = self.camera.id
        if self.clips is not None:
            self.clips.push(t, frame, self.tracks)
        if self.view is not None:
            event = self.view.update(frame, t)
            if event is not None:
                self.health(event, frame)
            if self.view.changed:
                return  # view changed: detection runs for the picture, rules do not
        for tr in self.tracks:
            first = self._seen.get(tr.id, (t, t))[0]
            self._seen[tr.id] = (first, t)
        self._seen = {k: v for k, v in self._seen.items() if t - v[1] < 60}
        if self.faces is not None:
            t1 = time.perf_counter()
            scores = self.faces.score(frame, self.tracks, self.camera.imgsz)
            self.infer_ms += (time.perf_counter() - t1) * 1000
            self.facing = self._face_memory.update(scores, t)
        for zone in self.zones:
            zone.update(self.tracks, t, self.facing)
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
        for zone in self.zones:
            self.headcounts.update(zone.zone.name, len(zone.inside), t)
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
        local = self.wall(t).time() if self.wall is not None else None
        for rule in self.rules:
            for alert in rule.update(t, self.age, local):
                log.info("%s: ALERT %s: %s", cam, alert.rule, alert.text)
                self.events.alert(cam, alert)
                if self.summary is not None:
                    self.summary.alerts.append(alert)
                self.alerts.append((t, alert))
                if self.clips is not None:
                    self.clips.trigger(alert)
        self.alerts = [(ts, a) for ts, a in self.alerts if t - ts < 60]

    @property
    def paused(self) -> str:
        if self.view is not None and self.view.changed:
            return "view changed"
        if self.rules and all(r.off_schedule for r in self.rules):
            return "outside schedule"
        return ""

    def health(self, event: HealthEvent, frame: np.ndarray | None = None) -> None:
        """Record a health event (from the view check or the camera worker)."""
        log.warning("%s: HEALTH %s: %s", self.camera.id, event.kind, event.text)
        self.events.health(event)
        if self.summary is not None:
            self.summary.health.append(event)
        if self.on_health is not None:
            self.on_health(event, frame)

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
            paused=self.paused,
        )


def clip_recorder(
    site: SiteConfig,
    camera: Camera,
    fps: float,
    wall: Callable[[float], datetime],
    notifier: TelegramNotifier | None,
    live: bool = False,
) -> ClipRecorder:
    """A recorder whose finished clips go to Telegram with the brief's caption:
    rule text, camera, local time. In a live run (`live`) pipeline time is
    `time.monotonic()`, so the alert time goes along and the notifier logs
    how long the delivery took."""

    def on_clip(alert: Alert, path: Path) -> None:
        if notifier is None:
            return
        when = wall(alert.t).strftime("%H:%M:%S")
        notifier.send(
            f"{alert.text}\n{camera.id}, {when}",
            path,
            alert_at=alert.t if live else None,
        )

    return ClipRecorder(
        camera, site.clips, fps, lambda t: wall(t).strftime("%Y%m%d-%H%M%S"), on_clip
    )


def face_scorer(site: SiteConfig, cameras: list[Camera]) -> FaceScorer | None:
    """The pose model, loaded and warmed up only if one of the cameras has a
    zone with `facing_camera`."""
    needing = [c for c in cameras if any(z.facing_camera for z in c.zones)]
    if not needing:
        return None
    faces = make_faces(site.detector)
    for size in {c.imgsz or site.detector.imgsz for c in needing}:
        faces.warmup(size)
    return faces


def view_check(site: SiteConfig, camera: Camera) -> ViewCheck | None:
    """The "view changed" check for a camera, if it has a reference frame."""
    if not camera.reference_frame:
        log.warning("%s: no reference frame, view check disabled", camera.id)
        return None
    ref = cv2.imread(camera.reference_frame)
    if ref is None:
        log.warning(
            "%s: cannot read %s, view check disabled", camera.id, camera.reference_frame
        )
        return None
    h = site.health
    return ViewCheck(
        camera.id,
        ref,
        every=h.view_every_seconds,
        landmarks=[[tuple(p) for p in lm.polygon] for lm in camera.landmarks],
        min_inliers=h.view_min_inliers,
        max_shift_px=h.view_max_shift_px,
        max_rotation_deg=h.view_max_rotation_deg,
        max_scale=h.view_max_scale,
        min_sharpness=h.view_min_sharpness,
        min_brightness=h.view_min_brightness,
        checks=h.view_checks,
    )


def health_sender(
    site: SiteConfig, camera: Camera, notifier: TelegramNotifier | None
) -> Callable[[HealthEvent, np.ndarray | None], None]:
    """Sends a health event to Telegram; "view changed" goes with a picture
    of the reference and the current frame side by side."""

    def send(event: HealthEvent, frame: np.ndarray | None) -> None:
        photo = None
        if (
            event.kind == "view_changed"
            and frame is not None
            and camera.reference_frame
        ):
            ref = cv2.imread(camera.reference_frame)
            if ref is not None:
                out = Path(site.health.dir) / camera.id
                out.mkdir(parents=True, exist_ok=True)
                photo = out / f"{time.strftime('%Y%m%d-%H%M%S')}_view.jpg"
                cv2.imwrite(
                    str(photo), side_by_side(ref, frame), [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
        if notifier is not None:
            notifier.send(event.text, photo=photo)

    return send


def restart_text(previous: tuple[str, str]) -> str:
    started, last_seen = (datetime.fromisoformat(x) for x in previous)
    up = last_seen - started
    hours = up.total_seconds() / 3600
    return (
        f"cambox restarted at {datetime.now():%H:%M}; the previous run was up "
        f"{hours:.1f} h (since {started:%Y-%m-%d %H:%M}, last seen {last_seen:%H:%M})"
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
        offline: OfflineWatch | None = None,
    ) -> None:
        super().__init__(name=f"worker-{pipeline.camera.id}", daemon=True)
        self.offline = offline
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
        last_new = 0.0
        try:
            while not self._stopping.is_set():
                seq, frame = self.reader.latest()
                now = time.monotonic()
                if self.offline is not None:
                    event = self.offline.update(now - last_new < 2.0, now, self._wall)
                    if event is not None:
                        self.pipeline.health(event)
                if frame is not None:
                    if self.debug.enabled and not self._sinks:
                        self._open_sinks(*frame.shape[:2])
                    if seq != last_seq:
                        last_seq = seq
                        last_new = now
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
                    for zone, (peak, mean) in self.pipeline.headcounts.take().items():
                        self.store.headcount(self.camera.id, zone, peak, mean)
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
    mem_log: Path | None = None,
    mem_every: float = 3600.0,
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
    faces = face_scorer(site, cameras)
    store = Store(site.db)
    events = EventLog(events_path, wall_clock=True, store=store)
    rate = fps or site.processing_fps
    notifier = TelegramNotifier.from_env(site.telegram) if telegram else None
    run_id, previous = store.start_run()
    report = ReportScheduler(
        store,
        site,
        notifier.send
        if notifier
        else lambda text: log.info("daily summary:\n%s", text),
        run_id=run_id,
    )
    workers = [
        CameraWorker(
            Pipeline(
                c,
                detector,
                make_tracker(site.tracker, detector.names),
                events,
                alerting=site.alerting,
                clips=clip_recorder(site, c, rate, _live_wall, notifier, live=True),
                view=view_check(site, c),
                on_health=health_sender(site, c, notifier),
                wall=_live_wall,
                faces=faces,
            ),
            rate,
            debug,
            stop,
            store,
            OfflineWatch(
                c.id,
                site.health.offline_after_seconds,
                site.health.offline_remind_seconds,
            ),
        )
        for c in cameras
    ]
    if previous is not None:
        text = restart_text(previous)
        log.warning("HEALTH restart: %s", text)
        store.health(HealthEvent("box", "restart", text, time.monotonic()))
        if notifier is not None:
            notifier.send(text)
    log.info("%s: starting %d camera(s) at %g fps", site.site_name, len(workers), rate)
    for w in workers:
        w.start()
    report.start()
    memlog = None
    if mem_log is not None:
        memlog = MemLog(mem_log, mem_every, extra=lambda: app_stats(workers, notifier))
        memlog.start()
    while not stop.is_set():
        stop.wait(1.0)
    log.info("stopping")
    if memlog is not None:
        memlog.stop()
    report.stop()
    for w in workers:
        w.join(timeout=15)
    events.close()
    if notifier is not None:
        notifier.close()
    store.close()
    return 0


def app_stats(workers: list[CameraWorker], notifier: TelegramNotifier | None) -> dict:
    """Sizes of the state the box keeps between frames, for the memory log:
    live tracks and the tracker's own lists per camera, the clip buffer,
    the Telegram queue. A leak in our code would show up here first."""
    out: dict = {}
    for w in workers:
        p = w.pipeline
        d: dict = {"tracks": len(p.tracks), "seen": len(p._seen)}
        inner = getattr(p.tracker, "_tracker", None)
        if inner is not None:
            d["tracker"] = {
                k: len(getattr(inner, k, ()))
                for k in ("tracked_stracks", "lost_stracks", "removed_stracks")
            }
        if p.clips is not None:
            d["clip_buffer"] = len(p.clips._buffer)
        out[p.camera.id] = d
    if notifier is not None:
        out["telegram_pending"] = notifier.pending()
    return out


def replay(
    site: SiteConfig,
    camera_id: str,
    path: Path,
    fps: float | None = None,
    debug_write: bool = False,
    debug_dir: Path = Path("data/debug"),
    events_path: Path | None = None,
    telegram: bool = False,
    clock: dt_time | None = None,
) -> int:
    """Process one video file as camera `camera_id`; print a summary at the end.

    Clips are written as in a live run; with `telegram` they are also sent,
    which is the easiest way to try the bot. Clip time stamps count from the
    start of the file. `clock` is the local time the file starts at; it makes
    rule schedules apply, without it they are ignored."""
    camera = site.camera(camera_id)
    reader = FileReader(str(path), fps or site.processing_fps)
    detector = make_detector(site.detector)
    detector.warmup(camera.imgsz or site.detector.imgsz)
    faces = face_scorer(site, [camera])
    summary = Summary()
    events = EventLog(events_path)
    notifier = TelegramNotifier.from_env(site.telegram) if telegram else None

    base = datetime.combine(datetime(2000, 1, 1), clock or dt_time(0, 0))

    def wall(t: float) -> datetime:
        return base + timedelta(seconds=t)

    scheduled = [r.id for r in camera.rules if r.schedule]
    if scheduled and clock is None:
        log.warning(
            "rules %s have a schedule; without --clock they run as always on",
            ", ".join(scheduled),
        )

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
        view=view_check(site, camera),
        on_health=health_sender(site, camera, notifier),
        wall=wall if clock is not None else None,
        faces=faces,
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
