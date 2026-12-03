"""Ultralytics backends: YOLO11 detection and ByteTrack tracking.

`YoloDetector` wraps one ultralytics YOLO model, as a .pt file or, with
`detector.tensorrt` on, as TensorRT FP16 engines built by `cambox export`
for each input shape in use. It is shared by the camera
workers and guarded by a lock, because an ultralytics model is not safe to
call from several threads at once; inference is short (a few ms for
YOLO11n on an RTX 3050, see docs/performance.md), so the lock costs
little. Batching all
cameras into one call is a later optimisation.

`YoloFaces` runs the YOLO11 pose model on a frame and tells, per track,
how clearly the face is turned to the camera, for zones with
`facing_camera`. It is loaded only when such a zone exists.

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


class _Model:
    """One YOLO model as a .pt file plus, with TensorRT on, the FP16 engine
    built by `cambox export` for each input shape in use."""

    def __init__(self, path: str, task: str, cfg: DetectorConfig) -> None:
        self.path = path
        self.task = task
        self.tensorrt = cfg.tensorrt
        self.device = _pick_device(cfg.device)
        self.half = cfg.half and self.device != "cpu"
        self.pt = YOLO(path)
        self._engines: dict[tuple[int, int], YOLO | None] = {}
        self._lock = threading.Lock()

    def predict(self, frame: np.ndarray, size: int, **kw):
        """One frame through the engine for its shape, or the .pt model;
        `kw` are extra ultralytics predict arguments (conf, classes, ...)."""
        shape = input_shape(size, frame.shape[:2])
        with self._lock:
            model, is_engine = self.pick(shape)
            return model.predict(
                frame,
                imgsz=list(shape) if is_engine else size,
                device=self.device,
                quantize=None if is_engine or not self.half else "fp16",
                verbose=False,
                **kw,
            )[0]

    def pick(self, shape: tuple[int, int]) -> tuple[YOLO, bool]:
        """The engine for this input shape if TensorRT is on and it was
        built, else the .pt model. Returns (model, is_engine)."""
        if not self.tensorrt or self.device == "cpu":
            return self.pt, False
        if shape not in self._engines:
            path = engine_path(self.path, shape)
            if path.exists():
                self._engines[shape] = YOLO(str(path), task=self.task)
                log.info("using %s", path)
            else:
                self._engines[shape] = None
                log.warning(
                    "%s missing, run `cambox export`; using %s", path, self.path
                )
        engine = self._engines[shape]
        return (engine, True) if engine is not None else (self.pt, False)


class YoloDetector:
    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self._model = _Model(cfg.model, "detect", cfg)
        self.device = self._model.device
        self.half = self._model.half
        self.names: dict[int, str] = self._model.pt.names
        log.info(
            "detector %s on %s, imgsz %d, fp16=%s, tensorrt=%s",
            cfg.model,
            self.device,
            cfg.imgsz,
            self.half,
            cfg.tensorrt,
        )

    def warmup(
        self, imgsz: int | None = None, frame_hw: tuple[int, int] | None = None
    ) -> None:
        """Run one dummy inference so the first real frame is not slow."""
        size = imgsz or self.cfg.imgsz
        h, w = frame_hw or (1080, 1920)
        self.detect(np.zeros((h, w, 3), dtype=np.uint8), imgsz=size)

    def detect(self, frame: np.ndarray, imgsz: int | None = None) -> Detections:
        result = self._model.predict(
            frame,
            imgsz or self.cfg.imgsz,
            conf=self.cfg.conf,
            classes=self.cfg.classes,
            # One box per object even when it scores as car and truck at
            # once; the rules do not tell vehicle classes apart.
            agnostic_nms=True,
        )
        boxes = result.boxes
        return Detections(
            xyxy=boxes.xyxy.cpu().numpy().astype(np.float32),
            conf=boxes.conf.cpu().numpy().astype(np.float32),
            cls=boxes.cls.cpu().numpy().astype(int),
        )


# COCO key points 0-2: nose, left eye, right eye.
FACE_POINTS = slice(0, 3)
FACE_IOU = 0.5  # a pose box must overlap the track's box this much to count


class YoloFaces:
    """Face-to-camera score per track from the YOLO11 pose model.

    The pose model runs on the whole frame; the pose box that overlaps a
    track's box best gives the confidence of its nose and eye key points,
    and the largest of the three is the score. Measured on the counter
    footage: 0.9 and above for someone facing the camera, below 0.2 for the
    back of a head, 0.2 to 0.4 while a face is turned down to the counter
    for a moment. Medical masks do not matter, the eyes show and the model
    places the nose from the shape of the head. Tracks without a matching
    pose box are left out of the result (unknown, not zero).
    """

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self._model = _Model(cfg.pose_model, "pose", cfg)
        log.info("face scorer %s on %s", cfg.pose_model, self._model.device)

    def warmup(
        self, imgsz: int | None = None, frame_hw: tuple[int, int] | None = None
    ) -> None:
        size = imgsz or self.cfg.imgsz
        h, w = frame_hw or (1080, 1920)
        self._model.predict(np.zeros((h, w, 3), dtype=np.uint8), size, conf=0.2)

    def score(
        self, frame: np.ndarray, tracks: list[Track], imgsz: int | None = None
    ) -> dict[int, float]:
        people = [t for t in tracks if t.kind == "person"]
        if not people:
            return {}
        result = self._model.predict(frame, imgsz or self.cfg.imgsz, conf=0.2)
        if result.keypoints is None or len(result.boxes) == 0:
            return {}
        conf = result.keypoints.conf
        if conf is None:
            return {}
        boxes = result.boxes.xyxy.cpu().numpy()
        faces = conf[:, FACE_POINTS].max(dim=1).values.cpu().numpy()
        out: dict[int, float] = {}
        for t in people:
            ious = _iou(np.array(t.xyxy, dtype=np.float32), boxes)
            i = int(ious.argmax())
            if ious[i] >= FACE_IOU:
                out[t.id] = float(faces[i])
        return out


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one box with each of `boxes`, all as x1 y1 x2 y2."""
    ix = np.clip(
        np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None
    )
    iy = np.clip(
        np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None
    )
    inter = ix * iy
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-6)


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
