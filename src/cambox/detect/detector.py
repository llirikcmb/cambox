"""YOLO detection and ByteTrack tracking.

`Detector` wraps one ultralytics YOLO model. It is shared by the camera
workers and guarded by a lock, because an ultralytics model is not safe to
call from several threads at once; inference is short (about 7 ms for
YOLO11n at 640 px on an RTX 3050), so the lock costs little. Batching all
cameras into one call is a later optimisation.

`Tracker` is a thin wrapper around the ultralytics ByteTrack implementation
(already installed with YOLO), one instance per camera, since a tracker
keeps state between frames. Its output is a list of `Track` objects in
pixel coordinates of the full frame, with the anchor point used by the
rules: the bottom centre of the box (feet or wheels).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from cambox.config import DetectorConfig, TrackerConfig

log = logging.getLogger(__name__)


@dataclass
class Detections:
    """Raw detector output for one frame, in full-frame pixels."""

    xyxy: np.ndarray  # (n, 4) float32
    conf: np.ndarray  # (n,)
    cls: np.ndarray  # (n,) class ids

    @property
    def xywh(self) -> np.ndarray:
        """Centre x, centre y, width, height, which is what ByteTrack wants."""
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> Detections:
        # ByteTrack splits detections into high and low confidence sets by
        # boolean indexing the object it was given.
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])


VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "bicycle"}


def kind_of(label: str) -> str:
    """Collapse COCO labels into the two kinds the rules talk about."""
    return "vehicle" if label in VEHICLE_LABELS else label


@dataclass
class Track:
    id: int
    label: str  # COCO name: person, car, truck, ...
    conf: float
    xyxy: tuple[int, int, int, int]

    @property
    def kind(self) -> str:
        return kind_of(self.label)

    @property
    def anchor(self) -> tuple[int, int]:
        x1, _, x2, y2 = self.xyxy
        return (x1 + x2) // 2, y2


class Detector:
    def __init__(self, cfg: DetectorConfig) -> None:
        from ultralytics import YOLO  # slow import, keep it out of module load

        self.cfg = cfg
        self.device = _pick_device(cfg.device)
        self.half = cfg.half and self.device != "cpu"
        self._model = YOLO(cfg.model)
        self.names: dict[int, str] = self._model.names
        self._lock = threading.Lock()
        log.info(
            "detector %s on %s, imgsz %d, fp16=%s",
            cfg.model,
            self.device,
            cfg.imgsz,
            self.half,
        )

    def warmup(self, imgsz: int | None = None) -> None:
        """Run one dummy inference so the first real frame is not slow."""
        size = imgsz or self.cfg.imgsz
        self.detect(np.zeros((size, size, 3), dtype=np.uint8), imgsz=size)

    def detect(self, frame: np.ndarray, imgsz: int | None = None) -> Detections:
        with self._lock:
            result = self._model.predict(
                frame,
                imgsz=imgsz or self.cfg.imgsz,
                conf=self.cfg.conf,
                classes=self.cfg.classes,
                device=self.device,
                quantize="fp16" if self.half else None,
                verbose=False,
            )[0]
        boxes = result.boxes
        return Detections(
            xyxy=boxes.xyxy.cpu().numpy().astype(np.float32),
            conf=boxes.conf.cpu().numpy().astype(np.float32),
            cls=boxes.cls.cpu().numpy().astype(int),
        )


class Tracker:
    def __init__(self, cfg: TrackerConfig, names: dict[int, str]) -> None:
        from ultralytics.trackers import BYTETracker

        self._tracker = BYTETracker(SimpleNamespace(**cfg.model_dump()))
        self._names = names

    def update(self, det: Detections) -> list[Track]:
        # BYTETracker reads .conf, .xywh and .cls as numpy arrays and indexes
        # the object with boolean masks; Detections supports both.
        out = self._tracker.update(det)
        tracks = []
        for row in out:  # x1, y1, x2, y2, track_id, conf, cls, det_index
            x1, y1, x2, y2, tid, conf, cls = row[:7]
            tracks.append(
                Track(
                    id=int(tid),
                    label=self._names.get(int(cls), str(int(cls))),
                    conf=float(conf),
                    xyxy=(int(x1), int(y1), int(x2), int(y2)),
                )
            )
        return tracks


def _pick_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "0" if torch.cuda.is_available() else "cpu"
