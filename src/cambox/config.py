"""Schema of site.json, validated at start-up.

Coordinates are pixels of the camera's full frame (1920x1080 for the stand).
Zones and lines are drawn with tools/zone_editor.py, which also stores the
reference frame they were drawn on.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated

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

    @model_validator(mode="after")
    def unique_shape_names(self):
        names = [z.name for z in self.zones] + [ln.name for ln in self.lines]
        if len(names) != len(set(names)):
            raise ValueError(f"camera {self.id}: zone and line names must be unique")
        return self


class Telegram(BaseModel):
    chat_id: str
    bot_token_env: str = "TELEGRAM_BOT_TOKEN"


class DetectorConfig(BaseModel):
    """Detector shared by all cameras."""

    backend: str = "ultralytics"  # key in cambox.detect.DETECTORS
    model: str = "models/yolo11n.pt"  # downloaded by ultralytics if missing
    imgsz: int = Field(default=640, ge=320)
    # Low on purpose: ByteTrack starts tracks only above new_track_thresh
    # (0.25) and uses the weak detections to keep existing tracks alive.
    conf: float = Field(default=0.1, gt=0, lt=1)
    half: bool = True  # FP16 on GPU
    device: str = "auto"  # "auto", "cpu", "0", ...
    # COCO class ids kept: person, bicycle, car, motorcycle, bus, truck
    classes: list[int] = [0, 1, 2, 3, 5, 7]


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


class SiteConfig(BaseModel):
    site_name: str
    cameras: list[Camera] = Field(min_length=1)
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    # Optional for now so that the development stand runs without a bot.
    telegram: Telegram | None = None
    offline_after_seconds: int = 60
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


def save(site: SiteConfig, path: str | Path) -> None:
    """Write site.json, keeping whatever else the file holds.

    Only the per-camera `reference_frame`, `zones` and `lines` are replaced;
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
        for key in ("zones", "lines"):
            shapes = [s.model_dump() for s in getattr(cam, key)]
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
