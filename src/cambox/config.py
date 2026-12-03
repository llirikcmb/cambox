"""Schema of site.json, validated at start-up.

Coordinates are pixels of the camera's full frame (1920x1080 for the stand).
Zones and lines are drawn with tools/zone_editor.py, which also stores the
reference frame they were drawn on.
"""

from __future__ import annotations

import json
import re
from datetime import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

Coord = Annotated[int, Field(ge=0)]
Point = tuple[Coord, Coord]


class Zone(BaseModel):
    name: str
    polygon: list[Point] = Field(min_length=3)
    # Object kinds this zone watches: "person", "vehicle" or both. Only
    # these are counted as inside and get a dwell timer.
    watch: list[str] = ["person", "vehicle"]
    # Dwell timer tolerance. `grace_seconds`: how long a track may be missing
    # before its stay ends. Handover: a new track of the same kind that shows
    # up within `handover_seconds` and `handover_px` of where a track was
    # lost continues that track's timer (the tracker lost the person behind
    # a parked car and gave them a new id).
    grace_seconds: float = Field(default=1.5, ge=0)
    handover_seconds: float = Field(default=5.0, ge=0)
    handover_px: int = Field(default=100, ge=0)
    # Which point of the box is tested against the polygon: "bottom" is the
    # bottom centre (feet, wheels); "centre" is the box centre, for views
    # where the feet are hidden, such as customers behind a counter.
    anchor: Literal["bottom", "centre"] = "bottom"
    # Boxes narrower or lower than this (full-frame pixels) are not inside:
    # people further from the camera than the zone, seen through it. 0 is off.
    min_width: int = Field(default=0, ge=0)
    min_height: int = Field(default=0, ge=0)
    # A track inside for longer than this stops counting (someone seated
    # right behind a queue, staff); its timer keeps running so it does not
    # come back as a newcomer. Not for zones with dwell rules. None is off.
    max_dwell_seconds: float | None = Field(default=None, gt=0)
    # Count only people whose face is turned to the camera. Needs the pose
    # model (detector.pose_model) on this camera's frames. For a counter
    # seen from behind the staff: customers face the camera, people seated
    # at the tables behind them with their back to it do not.
    facing_camera: bool = False


# Zone options written to site.json only when they differ from the default.
_ZONE_OPTIONAL = {
    "anchor": "bottom",
    "min_width": 0,
    "min_height": 0,
    "max_dwell_seconds": None,
    "facing_camera": False,
}


class Line(BaseModel):
    """A segment from a to b with a direction.

    The forward direction is the left-hand side of a->b (the arrow shown in
    the editor). `forward` and `backward` are the labels a crossing gets in
    counts and alerts, for example "in" / "out".
    """

    name: str
    a: Point
    b: Point
    forward: str = "in"
    backward: str = "out"
    # Object kinds counted on this line, see Zone.watch.
    watch: list[str] = ["person", "vehicle"]
    # A track that crosses again within this many seconds (box jitter on a
    # vehicle standing on the line) is not counted again.
    cooldown_seconds: float = Field(default=3.0, ge=0)


class Landmark(BaseModel):
    """A polygon with fixed structure (facade, gate, fence) in which the
    "view changed" check looks for its key points. Optional: with none
    drawn, the whole frame is used."""

    name: str
    polygon: list[Point] = Field(min_length=3)


class Rule(BaseModel):
    """One alert rule of the brief (section 4) bound to a zone.

    `enter`: alert as soon as a watched object is inside the zone (R1).
    `dwell`: alert when a watched object has been inside for `seconds` (R2,
    R4); the caption gets the measured time.
    `crowd`: alert when more than `limit` watched objects are inside for
    `seconds` (R5 queue, R7), and an all-clear when the count has been back
    under the limit for `clear_seconds` (R6, R8).

    Every rule produces one alert per episode: the episode starts when the
    condition becomes true and ends when it has been false for
    `release_seconds`; after an alert the rule is silent for
    `cooldown_seconds`; a track younger than `debounce_seconds` is ignored.
    The three defaults come from `SiteConfig.alerting`.
    `schedule` limits the rule to a daily window of local time,
    "18:00-07:00" (may cross midnight); outside it the rule is off and an
    open episode ends without a message. No schedule means around the clock.
    Line crossings (R3) are counts, not rules; see `Line`.
    """

    id: str  # R1, R2, ... as used in alerts and the summary
    type: Literal["enter", "dwell", "crowd"]
    zone: str
    # Object kinds the rule reacts to; defaults to the zone's `watch`.
    watch: list[str] | None = None
    # Caption template. Placeholders: {camera}, {zone}, {kind}, {label},
    # {duration} (dwell), {count} (crowd).
    text: str = ""
    seconds: float = Field(default=0, ge=0)  # dwell threshold / crowd hold time
    limit: int = Field(default=0, ge=0)  # crowd: alert above this many
    # crowd: the headcount is the median over this window, so that a person
    # the detector drops for a few frames does not reset the hold timer.
    smooth_seconds: float = Field(default=3.0, ge=0)
    clear_seconds: float = Field(default=60, ge=0)
    clear_id: str | None = None  # crowd: id of the all-clear alert (R8)
    clear_text: str = ""
    release_seconds: float | None = Field(default=None, ge=0)
    cooldown_seconds: float | None = Field(default=None, ge=0)
    debounce_seconds: float | None = Field(default=None, ge=0)
    schedule: str | None = None  # "HH:MM-HH:MM" local time, or always

    @model_validator(mode="after")
    def thresholds_present(self):
        if self.type == "dwell" and self.seconds <= 0:
            raise ValueError(f"rule {self.id}: dwell needs seconds > 0")
        if self.type == "crowd" and self.limit <= 0:
            raise ValueError(f"rule {self.id}: crowd needs limit > 0")
        if self.schedule is not None:
            try:
                start, end = parse_schedule(self.schedule)
            except ValueError as e:
                raise ValueError(f"rule {self.id}: {e}") from None
            if start == end:
                raise ValueError(f"rule {self.id}: schedule window is empty")
        return self

    @property
    def window(self) -> tuple[time, time] | None:
        return parse_schedule(self.schedule) if self.schedule else None


def parse_hhmm(text: str) -> time:
    """'18:00' -> time(18, 0)."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", text.strip())
    if not m or int(m[1]) > 23 or int(m[2]) > 59:
        raise ValueError(f"bad time {text!r}, expected HH:MM")
    return time(int(m[1]), int(m[2]))


def parse_schedule(text: str) -> tuple[time, time]:
    """'18:00-07:00' -> (time(18, 0), time(7, 0))."""
    parts = text.split("-")
    if len(parts) != 2:
        raise ValueError(f"bad schedule {text!r}, expected HH:MM-HH:MM")
    return parse_hhmm(parts[0]), parse_hhmm(parts[1])


def in_window(now: time, start: time, end: time) -> bool:
    """Is `now` inside [start, end)? A window with end <= start crosses
    midnight: 18:00-07:00 holds from 18:00 to 06:59."""
    if start < end:
        return start <= now < end
    return now >= start or now < end


class Alerting(BaseModel):
    """Episode behaviour shared by all rules (brief, section 4)."""

    release_seconds: float = Field(default=30, ge=0)
    cooldown_seconds: float = Field(default=60, ge=0)
    debounce_seconds: float = Field(default=1.0, ge=0)


class Camera(BaseModel):
    id: str
    rtsp_url: str
    # Frame the zones were drawn on; also the baseline for the "view changed" check.
    reference_frame: str | None = None
    # Detector input size for this camera; overrides detector.imgsz. Distant
    # objects (parking) may need 1280 at the price of ~4x inference time.
    imgsz: int | None = Field(default=None, ge=320)
    zones: list[Zone] = []
    lines: list[Line] = []
    rules: list[Rule] = []
    landmarks: list[Landmark] = []

    @model_validator(mode="after")
    def unique_shape_names(self):
        names = [z.name for z in self.zones] + [ln.name for ln in self.lines]
        if len(names) != len(set(names)):
            raise ValueError(f"camera {self.id}: zone and line names must be unique")
        zones = {z.name for z in self.zones}
        ids = []
        for r in self.rules:
            if r.zone not in zones:
                raise ValueError(
                    f"camera {self.id}: rule {r.id} uses unknown zone {r.zone!r}"
                )
            ids += [r.id] + ([r.clear_id] if r.clear_id else [])
        if len(ids) != len(set(ids)):
            raise ValueError(f"camera {self.id}: rule ids must be unique")
        return self


class Telegram(BaseModel):
    """Where alerts go. Token and chat id are secrets, so they are read from
    the environment (a `.env` file in the working directory is loaded at
    start-up); if either is missing, the box runs without Telegram."""

    bot_token_env: str = "TELEGRAM_BOT_TOKEN"
    chat_id_env: str = "TELEGRAM_CHAT_ID"
    # Alerts that pile up while Telegram is unreachable: above this many,
    # one summary message plus the most recent clips are sent instead.
    burst_limit: int = Field(default=10, ge=1)
    burst_clips: int = Field(default=3, ge=0)


class Clips(BaseModel):
    """Alert clips (brief, sections 5 and 8)."""

    dir: str = "data/clips"
    pre_seconds: float = Field(default=2.0, ge=0)
    post_seconds: float = Field(default=3.0, ge=0)
    max_width: int = Field(default=1280, ge=320)  # clips are downscaled to this
    keep_days: float = Field(default=7, gt=0)
    max_gb: float = Field(default=5.0, gt=0)


class DetectorConfig(BaseModel):
    """Detector shared by all cameras."""

    backend: str = "ultralytics"  # key in cambox.detect.DETECTORS
    model: str = "models/yolo11n.pt"  # downloaded by ultralytics if missing
    imgsz: int = Field(default=640, ge=320)
    # Low on purpose: ByteTrack starts tracks only above new_track_thresh
    # (0.25) and uses the weak detections to keep existing tracks alive.
    conf: float = Field(default=0.1, gt=0, lt=1)
    half: bool = True  # FP16 on GPU
    # Use TensorRT engines built by `cambox export` (one per input size and
    # aspect ratio, next to the .pt file); falls back to the .pt model for
    # any size without an engine.
    tensorrt: bool = False
    device: str = "auto"  # "auto", "cpu", "0", ...
    # COCO class ids kept: person, bicycle, car, motorcycle, bus, truck
    classes: list[int] = [0, 1, 2, 3, 5, 7]
    # Pose model behind `facing_camera` zones; loaded only if a zone asks for
    # it, run only on that camera's frames, same device and precision.
    pose_model: str = "models/yolo11n-pose.pt"


class TrackerConfig(BaseModel):
    """ByteTrack settings, one tracker per camera."""

    backend: str = "bytetrack"  # key in cambox.detect.TRACKERS
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = (
        80  # frames a lost track is kept, at processing_fps (8 s at 10 fps)
    )
    match_thresh: float = 0.8
    fuse_score: bool = True


class Health(BaseModel):
    """Health checks (brief, section 6)."""

    offline_after_seconds: float = Field(default=60, gt=0)
    offline_remind_seconds: float = Field(default=3600, gt=0)
    # View check against the reference frame: every `view_every_seconds`,
    # `view_checks` bad (or good) checks in a row switch the state. Key
    # points of the reference (inside the camera's landmarks, if any) are
    # matched in the current frame and a homography is fitted. The view is
    # bad when fewer than `view_min_inliers` points agree (lens covered,
    # scene unrecognisable) or the fitted motion exceeds `view_max_shift_px`
    # (full-frame pixels), `view_max_rotation_deg` or `view_max_scale`
    # (relative zoom). Sharpness is compared with the camera's own recent
    # frames, only while the image is brighter than `view_min_brightness`
    # (0-255), and is bad under `view_min_sharpness` of the recent median.
    view_every_seconds: float = Field(default=30, gt=0)
    view_checks: int = Field(default=2, ge=1)
    view_min_inliers: int = Field(default=15, ge=4)
    view_max_shift_px: float = Field(default=40, gt=0)
    view_max_rotation_deg: float = Field(default=2.0, gt=0)
    view_max_scale: float = Field(default=0.05, gt=0)
    view_min_sharpness: float = Field(default=0.3, ge=0, le=1)
    view_min_brightness: float = Field(default=40, ge=0, le=255)
    dir: str = "data/health"  # side-by-side pictures for "view changed"


class Report(BaseModel):
    """Daily summary and history retention (brief, section 7)."""

    at: str = Field(default="07:00", pattern=r"^\d{2}:\d{2}$")  # local time
    # Rows older than this are deleted at start-up and after each summary.
    # Samples (one per camera per minute) serve only the summary, so they
    # go sooner than crossings, stays and alerts.
    keep_days: float = Field(default=365, gt=0)
    keep_samples_days: float = Field(default=90, gt=0)


class SiteConfig(BaseModel):
    site_name: str
    cameras: list[Camera] = Field(min_length=1)
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    alerting: Alerting = Alerting()
    clips: Clips = Clips()
    telegram: Telegram = Telegram()
    report: Report = Report()
    health: Health = Health()
    db: str = "data/cambox.db"  # SQLite history; the daily summary is built from it
    # Frames per second taken from each camera for processing. The cameras
    # deliver 25-30, the rest is dropped (brief, section 8).
    processing_fps: float = Field(default=10, gt=0)

    @model_validator(mode="after")
    def unique_camera_ids(self):
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("camera ids must be unique")
        return self

    def camera(self, camera_id: str) -> Camera:
        for cam in self.cameras:
            if cam.id == camera_id:
                return cam
        raise KeyError(camera_id)


def load(path: str | Path) -> SiteConfig:
    with open(path) as f:
        return SiteConfig.model_validate_json(f.read())


_POINT = re.compile(r"\[\s+(-?\d+),\s+(-?\d+)\s+\]")
_WORDS = re.compile(r'\[\s+("[a-z_]+"(?:,\s+"[a-z_]+")*)\s+\]')


def _dump_shape(shape: BaseModel) -> dict:
    d = shape.model_dump()
    for k, default in _ZONE_OPTIONAL.items():
        if k in d and d[k] == default:
            del d[k]
    return d


def save(site: SiteConfig, path: str | Path) -> None:
    """Write site.json, keeping whatever else the file holds.

    Only the per-camera `reference_frame`, `zones`, `lines` and `landmarks`
    are replaced;
    other keys and their order stay as the author wrote them. Points are
    printed as `[x, y]` on one line.
    """
    path = Path(path)
    raw = (
        json.loads(path.read_text())
        if path.exists()
        else site.model_dump(exclude_none=True)
    )
    by_id = {c["id"]: c for c in raw.get("cameras", [])}
    for cam in site.cameras:
        entry = by_id.setdefault(cam.id, {"id": cam.id, "rtsp_url": cam.rtsp_url})
        if cam.reference_frame:
            entry["reference_frame"] = cam.reference_frame
        for key in ("zones", "lines", "landmarks"):
            shapes = [_dump_shape(s) for s in getattr(cam, key)]
            if shapes or key in entry:
                entry[key] = shapes
    raw["cameras"] = [by_id[c["id"]] for c in raw.get("cameras", [])] + [
        by_id[c.id]
        for c in site.cameras
        if c.id not in {r["id"] for r in raw.get("cameras", [])}
    ]
    text = json.dumps(raw, indent=2, ensure_ascii=False)
    text = _POINT.sub(r"[\1, \2]", text)
    text = _WORDS.sub(lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)
    path.write_text(text + "\n")
