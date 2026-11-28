"""Drawing of the debug picture.

For now only a one-line HUD (camera id, processing FPS, wall clock) so that a
debug stream can be told apart from its source. Zones, boxes, track ids and
rule timers will be added here once the pipeline produces them.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw(frame: np.ndarray, camera_id: str, fps: float) -> np.ndarray:
    out = frame.copy()
    text = f"{camera_id}  {fps:4.1f} fps  {time.strftime('%H:%M:%S')}"
    (w, h), _ = cv2.getTextSize(text, _FONT, 0.7, 2)
    cv2.rectangle(out, (8, 8), (8 + w + 12, 8 + h + 14), (0, 0, 0), cv2.FILLED)
    cv2.putText(out, text, (14, 8 + h + 5), _FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out
