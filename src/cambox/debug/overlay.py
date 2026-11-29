"""Drawing of the debug picture.

`draw_shapes` paints the zones and lines of a camera; it is shared by the
zone editor and the debug output. `draw_hud` adds the one-line status.
Boxes, track ids and rule timers will be added once the pipeline produces
them.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from cambox.config import Camera, Line, Zone

_FONT = cv2.FONT_HERSHEY_SIMPLEX
ZONE_COLOR = (0, 200, 255)  # BGR: amber
LINE_COLOR = (255, 160, 0)  # BGR: blue
HIGHLIGHT = (0, 255, 0)


def _label(
    img: np.ndarray, text: str, at: tuple[int, int], color: tuple[int, int, int]
) -> None:
    x, y = at
    (w, h), _ = cv2.getTextSize(text, _FONT, 0.6, 2)
    cv2.rectangle(img, (x, y - h - 8), (x + w + 8, y + 2), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (x + 4, y - 3), _FONT, 0.6, color, 2, cv2.LINE_AA)


def draw_zone(img: np.ndarray, zone: Zone, color=ZONE_COLOR, fill: bool = True) -> None:
    pts = np.array(zone.polygon, dtype=np.int32)
    if fill:
        layer = img.copy()
        cv2.fillPoly(layer, [pts], color)
        cv2.addWeighted(layer, 0.2, img, 0.8, 0, dst=img)
    cv2.polylines(
        img, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA
    )
    _label(img, zone.name, (int(pts[:, 0].min()), int(pts[:, 1].min())), color)


def draw_line(img: np.ndarray, line: Line, color=LINE_COLOR) -> None:
    a, b = np.array(line.a, float), np.array(line.b, float)
    cv2.line(img, line.a, line.b, color, 3, cv2.LINE_AA)
    # Arrow for the forward direction: left-hand normal of a->b.
    d = b - a
    n = np.array([d[1], -d[0]])
    if np.linalg.norm(n) > 0:
        n = n / np.linalg.norm(n) * 40
    mid = (a + b) / 2
    tip = mid + n
    cv2.arrowedLine(
        img,
        tuple(mid.astype(int)),
        tuple(tip.astype(int)),
        color,
        2,
        cv2.LINE_AA,
        tipLength=0.4,
    )
    _label(
        img,
        f"{line.name} ({line.forward} ->)",
        (int(min(a[0], b[0])), int(min(a[1], b[1]))),
        color,
    )


def draw_shapes(img: np.ndarray, camera: Camera, skip: str | None = None) -> None:
    """Draw every zone and line of the camera in place, except the one named `skip`."""
    for zone in camera.zones:
        if zone.name != skip:
            draw_zone(img, zone)
    for line in camera.lines:
        if line.name != skip:
            draw_line(img, line)


def draw_hud(img: np.ndarray, camera_id: str, fps: float) -> None:
    text = f"{camera_id}  {fps:4.1f} fps  {time.strftime('%H:%M:%S')}"
    (w, h), _ = cv2.getTextSize(text, _FONT, 0.7, 2)
    cv2.rectangle(img, (8, 8), (8 + w + 12, 8 + h + 14), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (14, 8 + h + 5), _FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def draw(frame: np.ndarray, camera: Camera, fps: float) -> np.ndarray:
    out = frame.copy()
    draw_shapes(out, camera)
    draw_hud(out, camera.id, fps)
    return out
