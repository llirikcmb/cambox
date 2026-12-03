"""Drawing of the debug picture.

`draw_shapes` paints the zones and lines of a camera; it is shared by the
zone editor and the debug output. With a `FrameInfo` it also shows zone
occupancy, line counters and highlights a line that was just crossed.
`draw_tracks` adds the tracked boxes with ids and anchor points, flashing
the one that triggered an event, `draw_hud` the one-line status and
`draw_event_log` the last crossings and alerts. A zone whose rule is in
an active episode is drawn in red.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from cambox.config import Camera, Line, Zone
from cambox.detect import Track
from cambox.rules import Alert, Crossing

_FONT = cv2.FONT_HERSHEY_SIMPLEX
ZONE_COLOR = (0, 200, 255)  # BGR: amber
COUNTED = (255, 255, 255)  # tracks inside a zone
LINE_COLOR = (255, 160, 0)  # BGR: blue
HIGHLIGHT = (0, 255, 0)
TRACK_COLORS = {"person": (80, 220, 80), "bicycle": (200, 200, 80)}  # others: vehicles
VEHICLE_COLOR = (80, 120, 255)
FLASH = (255, 255, 255)
ALERT = (60, 60, 255)  # BGR: red
LANDMARK = (200, 200, 200)  # BGR: grey, for the view-check landmarks


@dataclass
class FrameInfo:
    """Everything the debug picture shows besides the frame itself."""

    tracks: list[Track] = field(default_factory=list)
    fps: float = 0.0
    infer_ms: float = 0.0
    line_counts: dict[str, dict[str, int]] = field(
        default_factory=dict
    )  # line -> label -> n
    zone_counts: dict[str, int] = field(default_factory=dict)  # zone -> tracks inside
    recent: list[tuple[float, Crossing]] = field(default_factory=list)
    alerts: list[tuple[float, Alert]] = field(default_factory=list)
    active_zones: set[str] = field(default_factory=set)  # zones with a live episode
    dwell: dict[int, list[tuple[str, float]]] = field(
        default_factory=dict
    )  # track -> [(zone, s)]  # (wall time, event)
    flash_seconds: float = 1.0
    log_seconds: float = 8.0
    # Pipeline clock of this frame and how to print a clock value. Live runs
    # use monotonic time and print wall-clock, replays use stream seconds.
    now: float = 0.0
    fmt: Callable[[float], str] = lambda t: ""
    clock_label: str = ""
    paused: str = ""  # why the rules are paused ("view changed"), if they are


def _label(
    img: np.ndarray, text: str, at: tuple[int, int], color: tuple[int, int, int]
) -> None:
    x, y = at
    (w, h), _ = cv2.getTextSize(text, _FONT, 0.6, 2)
    cv2.rectangle(img, (x, y - h - 8), (x + w + 8, y + 2), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (x + 4, y - 3), _FONT, 0.6, color, 2, cv2.LINE_AA)


def draw_zone(
    img: np.ndarray,
    zone: Zone,
    color=ZONE_COLOR,
    fill: bool = True,
    count: int | None = None,
) -> None:
    pts = np.array(zone.polygon, dtype=np.int32)
    if fill:
        layer = img.copy()
        cv2.fillPoly(layer, [pts], color)
        cv2.addWeighted(layer, 0.2, img, 0.8, 0, dst=img)
    cv2.polylines(
        img, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA
    )
    text = zone.name if count is None else f"{zone.name}: {count}"
    _label(img, text, (int(pts[:, 0].min()), int(pts[:, 1].min())), color)


def draw_line(
    img: np.ndarray,
    line: Line,
    color=LINE_COLOR,
    counts: dict[str, int] | None = None,
    flash: bool = False,
) -> None:
    a, b = np.array(line.a, float), np.array(line.b, float)
    if flash:
        cv2.line(img, line.a, line.b, FLASH, 9, cv2.LINE_AA)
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
    text = f"{line.name} ({line.forward} ->)"
    if counts is not None:
        text = (
            f"{line.name}  {line.forward} {counts.get(line.forward, 0)}"
            f"  {line.backward} {counts.get(line.backward, 0)}"
        )
    _label(img, text, (int(min(a[0], b[0])), int(min(a[1], b[1]))), color)


def draw_shapes(
    img: np.ndarray,
    camera: Camera,
    skip: str | None = None,
    info: FrameInfo | None = None,
) -> None:
    """Draw every zone and line of the camera in place, except the one named `skip`.

    With `info`, zone labels carry the occupancy, line labels the counters,
    and a line that was just crossed is highlighted.
    """
    flashing = set()
    if info is not None:
        flashing = {
            ev.line for ts, ev in info.recent if info.now - ts < info.flash_seconds
        }
    for lm in camera.landmarks:
        if lm.name != skip:
            pts = np.array(lm.polygon, dtype=np.int32)
            cv2.polylines(img, [pts], True, LANDMARK, 1, cv2.LINE_AA)
            _label(
                img,
                f"landmark {lm.name}",
                (int(pts[:, 0].min()), int(pts[:, 1].min())),
                LANDMARK,
            )
    for zone in camera.zones:
        if zone.name != skip:
            active = info is not None and zone.name in info.active_zones
            draw_zone(
                img,
                zone,
                color=ALERT if active else ZONE_COLOR,
                count=info.zone_counts.get(zone.name) if info else None,
            )
    for line in camera.lines:
        if line.name != skip:
            draw_line(
                img,
                line,
                counts=info.line_counts.get(line.name) if info else None,
                flash=line.name in flashing,
            )


def draw_tracks(
    img: np.ndarray,
    tracks: list[Track],
    flash_ids: dict[int, str] | None = None,
    dwell: dict[int, list[tuple[str, float]]] | None = None,
    anchor: str = "bottom",
) -> None:
    """`anchor` is the point the camera's zones test ("bottom" or "centre")."""
    flash_ids = flash_ids or {}
    dwell = dwell or {}
    for t in tracks:
        color = TRACK_COLORS.get(t.label, VEHICLE_COLOR)
        x1, y1, x2, y2 = t.xyxy
        if t.id in flash_ids:
            cv2.rectangle(img, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), FLASH, 6)
            cv2.putText(
                img,
                flash_ids[t.id].upper(),
                (x1, y2 + 36),
                _FONT,
                1.2,
                FLASH,
                3,
                cv2.LINE_AA,
            )
        if t.id in dwell:
            # Counted by a zone: thick white frame, so that who is in and
            # who is not can be told at a glance.
            cv2.rectangle(img, (x1, y1), (x2, y2), COUNTED, 4)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        point = t.anchor if anchor == "bottom" else ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.circle(img, point, 5, color, -1, cv2.LINE_AA)
        _label(img, f"#{t.id} {t.label} {t.conf:.2f}", (x1, max(y1, 20)), color)
        # Dwell time per zone, under the bottom-left corner of the box.
        for i, (zone, seconds) in enumerate(dwell.get(t.id, [])):
            _label(img, f"{zone} {seconds:.0f} s", (x1, y2 + 24 + 26 * i), ZONE_COLOR)


def draw_hud(
    img: np.ndarray,
    camera_id: str,
    fps: float,
    infer_ms: float = 0.0,
    n_tracks: int = 0,
    clock: str | None = None,
) -> None:
    clock = time.strftime("%H:%M:%S") if clock is None else clock
    text = f"{camera_id}  {fps:4.1f} fps  det {infer_ms:4.1f} ms  tracks {n_tracks}  {clock}"
    (w, h), _ = cv2.getTextSize(text, _FONT, 0.7, 2)
    cv2.rectangle(img, (8, 8), (8 + w + 12, 8 + h + 14), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (14, 8 + h + 5), _FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def draw_event_log(img: np.ndarray, info: FrameInfo) -> None:
    """Last crossings and alerts as text lines in the bottom-left corner,
    newest at the bottom; alerts stay visible longer and are red."""
    rows = [
        (
            ts,
            f"{info.fmt(ts)}  {ev.line} {ev.direction}  #{ev.track_id} {ev.label}",
            FLASH,
        )
        for ts, ev in info.recent
        if info.now - ts < info.log_seconds
    ] + [
        (ts, f"{info.fmt(ts)}  {a.rule}  {a.text}", ALERT)
        for ts, a in info.alerts
        if info.now - ts < 4 * info.log_seconds
    ]
    rows.sort(key=lambda r: r[0])
    y = img.shape[0] - 16
    for _, text, color in reversed(rows[-5:]):
        (w, h), _ = cv2.getTextSize(text, _FONT, 0.7, 2)
        cv2.rectangle(img, (8, y - h - 8), (8 + w + 12, y + 6), (0, 0, 0), cv2.FILLED)
        cv2.putText(img, text, (14, y), _FONT, 0.7, color, 2, cv2.LINE_AA)
        y -= h + 18


def draw(frame: np.ndarray, camera: Camera, info: FrameInfo) -> np.ndarray:
    out = frame.copy()
    draw_shapes(out, camera, info=info)
    flash_ids = {
        ev.track_id: ev.direction
        for ts, ev in info.recent
        if info.now - ts < info.flash_seconds
    }
    anchor = "centre" if any(z.anchor == "centre" for z in camera.zones) else "bottom"
    draw_tracks(out, info.tracks, flash_ids, info.dwell, anchor)
    draw_hud(
        out,
        camera.id,
        info.fps,
        info.infer_ms,
        len(info.tracks),
        info.clock_label or None,
    )
    draw_event_log(out, info)
    if info.paused:
        text = f"RULES PAUSED: {info.paused}"
        (w, h), _ = cv2.getTextSize(text, _FONT, 1.0, 3)
        x = (out.shape[1] - w) // 2
        cv2.rectangle(
            out, (x - 12, 50), (x + w + 12, 50 + h + 20), (0, 0, 0), cv2.FILLED
        )
        cv2.putText(out, text, (x, 50 + h + 8), _FONT, 1.0, ALERT, 3, cv2.LINE_AA)
    return out
