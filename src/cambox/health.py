"""Health checks of the brief, section 6: camera offline, camera view changed.

`OfflineWatch` is a small state machine fed by the camera worker: no fresh
frame for `after` seconds -> "offline"; while it lasts, a reminder at most
every `remind` seconds; the first frame after that -> "online" with the
outage length.

`ReferenceView` holds ORB key points of the reference frame the zones were
drawn on, taken inside the camera's landmark polygons if any (facades,
gates, fences: structure that survives weather and seasons). `view_change`
matches them in the current frame and fits a homography with RANSAC; the
number of inliers says whether the scene is recognisable at all (a covered
or blinded lens has none) and the homography says how far the camera moved:
shift of the image centre, rotation, scale. Lighting is handled by CLAHE
before ORB and by the binary descriptors themselves; a change of content
(cars, people, snow on the ground, leaves) removes some key points but
leaves the landmarks, which is why the decision is about geometry and a
minimum number of agreeing points, never about how similar the pictures
look. Sharpness (variance of the Laplacian) is compared with the camera's
own recent frames, not with the reference, and only in daylight, so dusk
and fog do not count as a lost focus.

`ViewCheck` turns that into "changed" / "restored" events with hysteresis:
`checks` bad checks in a row (every `every` seconds) before "changed", the
same number of good ones before "restored".
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH = 960  # working resolution for key points


@dataclass(frozen=True)
class HealthEvent:
    camera: str
    kind: str  # offline, reminder, online, view_changed, view_restored, restart
    text: str
    t: float


class OfflineWatch:
    def __init__(self, camera: str, after: float = 60.0, remind: float = 3600.0):
        self.camera = camera
        self.after = after
        self.remind = remind
        self.offline_since: float | None = None
        self._last_frame: float | None = None
        self._last_notice: float | None = None

    @property
    def offline(self) -> bool:
        return self.offline_since is not None

    def update(
        self, fresh: bool, now: float, clock: Callable[[float], str]
    ) -> HealthEvent | None:
        """`fresh`: a new frame arrived recently; `clock` prints a pipeline
        time as wall time for the texts."""
        if fresh:
            self._last_frame = now
            if self.offline_since is not None:
                minutes = (now - self.offline_since) / 60
                self.offline_since = None
                return HealthEvent(
                    self.camera,
                    "online",
                    f"Camera {self.camera} is back online (offline for {minutes:.0f} min)",
                    now,
                )
            return None
        if self._last_frame is None:
            self._last_frame = now  # start of the run: count from here
        if now - self._last_frame < self.after:
            return None
        if self.offline_since is None:
            self.offline_since = self._last_frame
            self._last_notice = now
            return HealthEvent(
                self.camera,
                "offline",
                f"Camera {self.camera} is offline since {clock(self._last_frame)}",
                now,
            )
        if self._last_notice is not None and now - self._last_notice >= self.remind:
            self._last_notice = now
            minutes = (now - self.offline_since) / 60
            return HealthEvent(
                self.camera,
                "reminder",
                f"Camera {self.camera} is still offline ({minutes:.0f} min)",
                now,
            )
        return None


def _prepare(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Grayscale, resized to WIDTH, contrast-normalised. Returns the image
    and the scale factor from full-frame pixels to it."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape
    scale = WIDTH / w
    gray = cv2.resize(gray, (WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray), scale


def sharpness(frame: np.ndarray) -> float:
    gray, _ = _prepare(frame)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(gray.mean())


@dataclass(frozen=True)
class ViewMetrics:
    inliers: int  # key points that agree with one rigid motion
    matches: int  # key points matched at all
    shift_px: float  # motion of the image centre, full-frame pixels
    rotation_deg: float
    scale: float  # 1.0 = same zoom


class ReferenceView:
    """Key points of the reference frame, computed once."""

    def __init__(
        self,
        frame: np.ndarray,
        landmarks: list[list[tuple[int, int]]] | None = None,
        features: int = 2000,
    ) -> None:
        self.shape = frame.shape[:2]
        gray, self.scale = _prepare(frame)
        self.mask = None
        if landmarks:
            self.mask = np.zeros(gray.shape, np.uint8)
            for poly in landmarks:
                pts = (np.array(poly, np.float32) * self.scale).astype(np.int32)
                cv2.fillPoly(self.mask, [pts], 255)
        self.orb = cv2.ORB_create(nfeatures=features)
        self.keypoints, self.descriptors = self.orb.detectAndCompute(gray, self.mask)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def __len__(self) -> int:
        return 0 if self.descriptors is None else len(self.keypoints)

    def compare(self, frame: np.ndarray) -> ViewMetrics:
        gray, _ = _prepare(frame)
        kps, des = self.orb.detectAndCompute(gray, None)
        if des is None or self.descriptors is None or len(kps) < 8:
            return ViewMetrics(0, 0, math.inf, 0.0, 0.0)
        pairs = self._matcher.knnMatch(self.descriptors, des, k=2)
        good = [
            m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance
        ]
        if len(good) < 8:
            return ViewMetrics(0, len(good), math.inf, 0.0, 0.0)
        src = np.float32([self.keypoints[m.queryIdx].pt for m in good])
        dst = np.float32([kps[m.trainIdx].pt for m in good])
        h, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if h is None:
            return ViewMetrics(0, len(good), math.inf, 0.0, 0.0)
        inliers = int(inl.sum())
        cx, cy = gray.shape[1] / 2, gray.shape[0] / 2
        moved = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), h)[0, 0]
        shift = float(np.hypot(moved[0] - cx, moved[1] - cy)) / self.scale
        rotation = math.degrees(math.atan2(h[1, 0], h[0, 0]))
        scale = math.sqrt(abs(h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0]))
        return ViewMetrics(inliers, len(good), shift, rotation, scale)


def view_change(
    reference: ReferenceView | np.ndarray, current: np.ndarray
) -> ViewMetrics:
    if not isinstance(reference, ReferenceView):
        reference = ReferenceView(reference)
    return reference.compare(current)


class ViewCheck:
    def __init__(
        self,
        camera: str,
        reference: np.ndarray,
        every: float = 30.0,
        landmarks: list[list[tuple[int, int]]] | None = None,
        min_inliers: int = 15,
        max_shift_px: float = 40.0,
        max_rotation_deg: float = 2.0,
        max_scale: float = 0.05,
        min_sharpness: float = 0.3,
        min_brightness: float = 40.0,
        checks: int = 2,
    ) -> None:
        self.camera = camera
        self.reference = ReferenceView(reference, landmarks)
        self.every = every
        self.min_inliers = min_inliers
        self.max_shift_px = max_shift_px
        self.max_rotation_deg = max_rotation_deg
        self.max_scale = max_scale
        self.min_sharpness = min_sharpness
        self.min_brightness = min_brightness
        self.checks = checks
        self.changed = False
        self.last: ViewMetrics | None = None
        self.last_reason = ""
        self._next = 0.0
        self._bad = 0
        self._good = 0
        self._sharp: deque[float] = deque(maxlen=20)  # recent good daylight values

    def reason(self, m: ViewMetrics, frame: np.ndarray) -> str:
        """Why the view is bad, empty if it is fine."""
        if m.inliers < self.min_inliers:
            return f"only {m.inliers} of {len(self.reference)} landmarks found"
        if m.shift_px > self.max_shift_px:
            return f"shifted by {m.shift_px:.0f} px"
        if abs(m.rotation_deg) > self.max_rotation_deg:
            return f"rotated by {m.rotation_deg:.1f} degrees"
        if abs(m.scale - 1) > self.max_scale:
            return f"zoom changed by {100 * (m.scale - 1):+.0f} %"
        if brightness(frame) >= self.min_brightness:
            value = sharpness(frame)
            if self._sharp and value < self.min_sharpness * float(
                np.median(self._sharp)
            ):
                return f"sharpness dropped to {100 * value / float(np.median(self._sharp)):.0f} % of normal"
            self._sharp.append(value)
        return ""

    def update(self, frame: np.ndarray, now: float) -> HealthEvent | None:
        if now < self._next:
            return None
        self._next = now + self.every
        self.last = m = self.reference.compare(frame)
        self.last_reason = why = self.reason(m, frame)
        if not why:
            self._bad, self._good = 0, self._good + 1
            if self.changed and self._good >= self.checks:
                self.changed = False
                return HealthEvent(
                    self.camera,
                    "view_restored",
                    f"Camera {self.camera}: view matches the reference again, rules resumed",
                    now,
                )
        else:
            self._good, self._bad = 0, self._bad + 1
            if not self.changed and self._bad >= self.checks:
                self.changed = True
                return HealthEvent(
                    self.camera,
                    "view_changed",
                    f"Camera {self.camera}: view has changed ({why}), rules paused. "
                    "Return the camera to its home preset; if the new view is meant "
                    "to stay, redraw the zones and restart.",
                    now,
                )
        return None


def side_by_side(
    reference: np.ndarray, current: np.ndarray, width: int = 1280
) -> np.ndarray:
    """Reference and current frame next to each other, for the Telegram photo."""
    half = width // 2

    def fit(img):
        h, w = img.shape[:2]
        return cv2.resize(img, (half, int(h * half / w)), interpolation=cv2.INTER_AREA)

    a, b = fit(reference), fit(current)
    h = min(a.shape[0], b.shape[0])
    out = np.hstack([a[:h], b[:h]])
    for x, label in ((8, "reference"), (half + 8, "now")):
        cv2.putText(
            out,
            label,
            (x, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            label,
            (x, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out
