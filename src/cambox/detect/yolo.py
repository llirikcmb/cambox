"""Ultralytics backends: YOLO11 detection and ByteTrack tracking.

`YoloDetector` wraps one ultralytics YOLO model, as a .pt file or, with
`detector.tensorrt` on, as TensorRT FP16 engines built by `cambox export`
for each input shape in use. It is shared by the camera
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
import math
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers import BYTETracker
from ultralytics.utils import events as _ul_events

from cambox.config import DetectorConfig, TrackerConfig
from cambox.detect.base import Detections, Track

# ultralytics ships with usage telemetry on (settings `sync`): every predict
# and export queues an event and the queue is posted to Google Analytics
# every 30 s. A box on a CCTV network talks to the cameras and to Telegram
# and nowhere else, so it is switched off here, before any model is loaded.
_ul_events.events.enabled = False

log = logging.getLogger(__name__)


def input_shape(imgsz: int, frame_hw: tuple[int, int] | None = None) -> tuple[int, int]:
    """(height, width) of the network input for a frame: the long side is
    `imgsz`, the short side follows the frame's aspect ratio (16:9 when
    unknown) rounded up to a multiple of 32. This is what ultralytics does
    for a .pt model with rectangular inference; TensorRT engines are built
    for exactly this shape so that they do no wasted work on padding."""
    h, w = frame_hw or (9, 16)
    short = math.ceil(imgsz * min(h, w) / max(h, w) / 32) * 32
    return (short, imgsz) if w >= h else (imgsz, short)


def engine_path(model: str, shape: tuple[int, int]) -> Path:
    stem = Path(model).stem
    return Path(model).with_name(f"{stem}_{shape[0]}x{shape[1]}_fp16.engine")


def export_engine(model: str, shape: tuple[int, int], force: bool = False) -> Path:
    """Build the TensorRT FP16 engine for `model` at `shape` (h, w); returns
    its path. Engines are bound to the GPU model, driver and TensorRT
    version, so this runs on the target machine, not at packaging time."""
    out = engine_path(model, shape)
    if out.exists() and not force:
        log.info("engine %s exists, skipping", out)
        return out
    log.info("building %s (a few minutes on a laptop GPU)", out)
    built = YOLO(model).export(
        format="engine", half=True, imgsz=list(shape), device=0, verbose=False
    )
    shutil.move(built, out)
    return out


class YoloDetector:
    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.device = _pick_device(cfg.device)
        self.half = cfg.half and self.device != "cpu"
        self._pt = YOLO(cfg.model)
        self.names: dict[int, str] = self._pt.names
        self._engines: dict[tuple[int, int], YOLO | None] = {}
        self._lock = threading.Lock()
        log.info(
            "detector %s on %s, imgsz %d, fp16=%s, tensorrt=%s",
            cfg.model,
            self.device,
            cfg.imgsz,
            self.half,
            cfg.tensorrt,
        )

    def _model_for(self, shape: tuple[int, int]) -> tuple[YOLO, bool]:
        """The engine for this input shape if TensorRT is on and it was
        built, else the .pt model. Returns (model, is_engine)."""
        if not self.cfg.tensorrt or self.device == "cpu":
            return self._pt, False
        if shape not in self._engines:
            path = engine_path(self.cfg.model, shape)
            if path.exists():
                self._engines[shape] = YOLO(str(path), task="detect")
                log.info("using %s", path)
            else:
                self._engines[shape] = None
                log.warning(
                    "%s missing, run `cambox export`; using %s", path, self.cfg.model
                )
        engine = self._engines[shape]
        return (engine, True) if engine is not None else (self._pt, False)

    def warmup(
        self, imgsz: int | None = None, frame_hw: tuple[int, int] | None = None
    ) -> None:
        """Run one dummy inference so the first real frame is not slow."""
        size = imgsz or self.cfg.imgsz
        h, w = frame_hw or (1080, 1920)
        self.detect(np.zeros((h, w, 3), dtype=np.uint8), imgsz=size)

    def detect(self, frame: np.ndarray, imgsz: int | None = None) -> Detections:
        size = imgsz or self.cfg.imgsz
        shape = input_shape(size, frame.shape[:2])
        with self._lock:
            model, is_engine = self._model_for(shape)
            result = model.predict(
                frame,
                imgsz=list(shape) if is_engine else size,
                conf=self.cfg.conf,
                classes=self.cfg.classes,
                # One box per object even when it scores as car and truck
                # at once; the rules do not tell vehicle classes apart.
                agnostic_nms=True,
                device=self.device,
                quantize=None if is_engine or not self.half else "fp16",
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
