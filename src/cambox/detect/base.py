"""The detector and tracker contract, independent of any ML framework.

The pipeline talks to a detector through three things: `detect(frame, imgsz)
-> Detections`, the class-id to name map `names` and `warmup()`; to a
tracker through `update(detections) -> list[Track]`; and, for zones with
`facing_camera`, to a face scorer through `score(frame, tracks, imgsz)`.
All three are `Protocol`s, so an implementation only needs the right
methods, no base class. Labels are
COCO names ("person", "car", ...), because the rules and `kind_of` are
written against them; a detector trained on other classes must map its
labels to COCO names in `names`.

This module has no heavy imports on purpose: the rules, the overlay and the
tests only need `Track` and `Detections` and must not pay for torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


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


class Detector(Protocol):
    """One model shared by all cameras; `detect` must be safe to call from
    several threads (take a lock inside if the framework is not)."""

    names: dict[int, str]  # class id -> COCO name

    def warmup(
        self, imgsz: int | None = None, frame_hw: tuple[int, int] | None = None
    ) -> None: ...

    def detect(self, frame: np.ndarray, imgsz: int | None = None) -> Detections: ...


class FaceScorer(Protocol):
    """Per track, how clearly the face is turned to the camera (0 to 1).
    Shared like the detector; `score` must be safe to call from several
    threads."""

    def warmup(
        self, imgsz: int | None = None, frame_hw: tuple[int, int] | None = None
    ) -> None: ...

    def score(
        self, frame: np.ndarray, tracks: list[Track], imgsz: int | None = None
    ) -> dict[int, float]: ...


class Tracker(Protocol):
    """One instance per camera; keeps state between frames."""

    def update(self, det: Detections) -> list[Track]: ...
