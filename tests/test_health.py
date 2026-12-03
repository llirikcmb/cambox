import cv2
import numpy as np

from cambox.app import Pipeline
from cambox.config import Alerting, Camera, Rule, TrackerConfig, Zone
from cambox.detect import Detections, make_tracker
from cambox.events import EventLog, Summary
from cambox.health import OfflineWatch, ViewCheck, view_change


def test_offline_watch_alerts_reminds_and_recovers():
    clock = lambda t: f"t={t:.0f}"
    w = OfflineWatch("cam", after=60, remind=3600)
    assert w.update(True, 0, clock) is None
    assert w.update(False, 30, clock) is None  # not yet
    ev = w.update(False, 61, clock)
    assert ev is not None and ev.kind == "offline"
    assert "since t=0" in ev.text  # the time of the last frame, not of the alert
    assert w.update(False, 1000, clock) is None  # no reminder before an hour
    ev = w.update(False, 61 + 3600, clock)
    assert ev is not None and ev.kind == "reminder"
    ev = w.update(True, 4200, clock)
    assert ev is not None and ev.kind == "online" and "70 min" in ev.text
    assert w.update(False, 4210, clock) is None  # fresh outage counts from 4200


def _scene(seed=0):
    """A frame with plenty of corners: rectangles and text on a textured ground."""
    rng = np.random.default_rng(seed)
    img = rng.integers(70, 110, (360, 640, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    for _ in range(60):
        x, y = int(rng.integers(0, 600)), int(rng.integers(0, 320))
        w, h = int(rng.integers(15, 60)), int(rng.integers(15, 40))
        cv2.rectangle(img, (x, y), (x + w, y + h), rng.integers(0, 255, 3).tolist(), -1)
    for i in range(6):
        cv2.putText(
            img,
            f"LANDMARK {i}",
            (20, 50 + 55 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3,
        )
    return img


def test_view_change_metrics():
    ref = _scene()
    same = view_change(ref, ref)
    assert same.inliers > 100 and same.shift_px < 1 and abs(same.scale - 1) < 0.01
    m = np.float32([[1, 0, 30], [0, 1, 10]])
    shifted = view_change(ref, cv2.warpAffine(ref, m, (640, 360)))
    assert shifted.inliers > 50 and 29 <= shifted.shift_px <= 34
    darker = view_change(ref, (ref * 0.4).astype(np.uint8))
    assert darker.inliers > 50 and darker.shift_px < 2  # lighting is not a move
    rot = cv2.getRotationMatrix2D((320, 180), 3, 1.0)
    rotated = view_change(ref, cv2.warpAffine(ref, rot, (640, 360)))
    assert 2.5 <= abs(rotated.rotation_deg) <= 3.5
    covered = view_change(ref, np.zeros_like(ref))
    assert covered.inliers == 0


def test_view_check_hysteresis_and_sharpness():
    ref = _scene()
    m = np.float32([[1, 0, 50], [0, 1, 0]])
    moved = cv2.warpAffine(ref, m, (640, 360))
    chk = ViewCheck("cam", ref, every=30, max_shift_px=20, checks=2)
    assert chk.update(moved, 0) is None  # first bad check
    assert chk.update(moved, 10) is None  # rate limited, not a check
    ev = chk.update(moved, 30)
    assert ev is not None and ev.kind == "view_changed" and chk.changed
    assert "shifted by 50 px" in ev.text and "home preset" in ev.text
    assert chk.update(ref, 60) is None  # first good check
    ev = chk.update(ref, 90)
    assert ev is not None and ev.kind == "view_restored" and not chk.changed
    # Focus lost: the landmarks still match, sharpness against recent frames
    # drops; dusk (dark frame) does not count.
    blurred = cv2.GaussianBlur(ref, (11, 11), 0)
    for t in (120, 150, 180):
        assert chk.update(ref, t) is None  # builds the sharpness baseline
    assert chk.update(blurred, 210) is None
    ev = chk.update(blurred, 240)
    assert ev is not None and "sharpness dropped" in ev.text
    chk2 = ViewCheck("cam", ref, every=30, checks=1)
    chk2.update(ref, 0)
    dusk = (blurred * 0.2).astype(np.uint8)
    assert chk2.update(dusk, 30) is None and chk2.last_reason == ""


class FakeDetector:
    def __init__(self) -> None:
        self.names = {0: "person", 2: "car"}
        self.boxes: list[tuple[int, int, int, int, int]] = []

    def warmup(self, imgsz=None) -> None:
        pass

    def detect(self, frame, imgsz=None) -> Detections:
        arr = np.array(self.boxes, dtype=np.float32).reshape(-1, 5)
        return Detections(
            xyxy=arr[:, :4],
            conf=np.full(len(arr), 0.9, np.float32),
            cls=arr[:, 4].astype(int),
        )


def test_pipeline_pauses_rules_while_view_changed():
    ref = _scene()
    m = np.float32([[1, 0, 80], [0, 1, 0]])
    moved = cv2.warpAffine(ref, m, (640, 360))
    camera = Camera(
        id="cam",
        rtsp_url="rtsp://x",
        zones=[Zone(name="z", polygon=[(0, 0), (640, 0), (640, 360), (0, 360)])],
        rules=[Rule(id="R1", type="enter", zone="z")],
    )
    det = FakeDetector()
    det.boxes = [(100, 100, 180, 300, 2)]
    summary = Summary()
    health = []
    pipe = Pipeline(
        camera,
        det,
        make_tracker(TrackerConfig(), det.names),
        EventLog(None),
        summary,
        Alerting(),
        view=ViewCheck("cam", ref, every=5, max_shift_px=20, checks=1),
        on_health=lambda ev, frame: health.append(ev.kind),
    )
    for i in range(100):  # 10 s of a moved camera: rules must stay silent
        pipe.process(moved, i / 10)
    assert health == ["view_changed"] and pipe.paused == "view changed"
    assert summary.alerts == []
    for i in range(100, 200):  # view back: rules resume and R1 fires
        pipe.process(ref, i / 10)
    assert health == ["view_changed", "view_restored"] and pipe.paused == ""
    assert [a.rule for a in summary.alerts] == ["R1"]
