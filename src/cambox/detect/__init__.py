"""Detection and tracking behind two small protocols.

`make_detector` and `make_tracker` pick the implementation named by
`detector.backend` / `tracker.backend` in `site.json` and import it on
demand. Adding a backend means a new module with a class that satisfies the
protocol in `base.py` and one line in the tables below; the pipeline does
not change. Default: ultralytics YOLO11 + ByteTrack (AGPL-3.0).
"""

from __future__ import annotations

from importlib import import_module

from cambox.config import DetectorConfig, TrackerConfig
from cambox.detect.base import (
    Detections,
    Detector,
    FaceScorer,
    Track,
    Tracker,
    kind_of,
)

DETECTORS = {
    "ultralytics": "cambox.detect.yolo:YoloDetector",
}
FACES = {
    "ultralytics": "cambox.detect.yolo:YoloFaces",
}
TRACKERS = {
    "bytetrack": "cambox.detect.yolo:ByteTracker",
}


def _load(table: dict[str, str], kind: str, name: str):
    try:
        module, cls = table[name].split(":")
    except KeyError:
        known = ", ".join(sorted(table))
        raise ValueError(f"unknown {kind} backend {name!r}; known: {known}") from None
    return getattr(import_module(module), cls)


def make_detector(cfg: DetectorConfig) -> Detector:
    return _load(DETECTORS, "detector", cfg.backend)(cfg)


def make_tracker(cfg: TrackerConfig, names: dict[int, str]) -> Tracker:
    return _load(TRACKERS, "tracker", cfg.backend)(cfg, names)


def make_faces(cfg: DetectorConfig) -> FaceScorer:
    return _load(FACES, "face scorer", cfg.backend)(cfg)


__all__ = [
    "Detections",
    "Detector",
    "FaceScorer",
    "Track",
    "Tracker",
    "kind_of",
    "make_detector",
    "make_faces",
    "make_tracker",
]
