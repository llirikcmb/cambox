"""Ultralytics backends: YOLO11 detection and ByteTrack tracking.

`YoloDetector` wraps one ultralytics YOLO model. It is shared by the camera
workers and guarded by a lock, because an ultralytics model is not safe to
call from several threads at once; inference is short (about 7 ms for
YOLO11n at 640 px on an RTX 3050), so the lock costs little. Batching all
cameras into one call is a later optimisation.

`ByteTracker` is a thin wrapper around the ultralytics ByteTrack
implementation (already installed with YOLO). Its output is a list of
`Track` objects in pixel coordinates of the full frame.

This module is imported only by the factories in `cambox.detect`, so the
slow ultralytics and torch imports happen when a detector is created, not
when the package is loaded.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers import BYTETracker

from cambox.config import DetectorConfig, TrackerConfig
from cambox.detect.base import Detections, Track

log = logging.getLogger(__name__)


class YoloDetector:
    def __init__(self, cfg: DetectorConfig) -> None:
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
                # One box per object even when it scores as car and truck
                # at once; the rules do not tell vehicle classes apart.
                agnostic_nms=True,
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


class ByteTracker:
    def __init__(self, cfg: TrackerConfig, names: dict[int, str]) -> None:
        args = cfg.model_dump(exclude={"backend"})
        self._tracker = BYTETracker(SimpleNamespace(**args))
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
    return "0" if torch.cuda.is_available() else "cpu"
