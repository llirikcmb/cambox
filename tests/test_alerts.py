from datetime import datetime, timedelta

import numpy as np

from cambox.app import Pipeline
from cambox.config import Alerting, Camera, Rule, TrackerConfig, Zone
from cambox.detect import Detections, make_tracker
from cambox.events import EventLog, Summary
from cambox.rules import Episode, fmt_duration


def test_fmt_duration():
    assert fmt_duration(45) == "45 s"
    assert fmt_duration(60) == "1 min"
    assert fmt_duration(90) == "1.5 min"


def test_episode_one_alert_per_episode_with_release():
    ep = Episode(hold=0, release=30, cooldown=0)
    assert ep.update(True, 0) == "start"
    assert ep.update(True, 10) is None  # still true: no new alert
    assert ep.update(False, 20) is None  # false, but inside release time
    assert ep.update(True, 30) is None  # back before release: same episode
    assert ep.update(False, 40) is None
    assert ep.update(False, 69) is None
    assert ep.update(False, 70) == "end"  # false for 30 s
    assert ep.update(True, 80) == "start"


def test_episode_hold_and_cooldown():
    ep = Episode(hold=30, release=60, cooldown=120)
    assert ep.update(True, 0) is None
    assert ep.update(True, 29) is None
    assert ep.update(True, 30) == "start"
    assert ep.update(False, 31) is None
    assert ep.update(False, 91) == "end"
    # A new episode right after the alert is silent (cooldown from the alert).
    assert ep.update(True, 92) is None
    assert ep.update(True, 122) == "silent"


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


def _pipeline(rules, alerting=None, wall=None):
    camera = Camera(
        id="cam",
        rtsp_url="rtsp://x",
        zones=[Zone(name="z", polygon=[(0, 0), (600, 0), (600, 300), (0, 300)])],
        rules=rules,
    )
    det = FakeDetector()
    summary = Summary()
    pipe = Pipeline(
        camera,
        det,
        make_tracker(TrackerConfig(), det.names),
        EventLog(None),
        summary,
        alerting or Alerting(),
        wall=wall,
    )
    return pipe, det, summary


def _box(x, cls=2):
    return (x - 40, 100, x + 40, 200, cls)


def test_enter_and_dwell_rules():
    pipe, det, summary = _pipeline(
        [
            Rule(id="R1", type="enter", zone="z", text="{kind} at the doors"),
            Rule(
                id="R2",
                type="dwell",
                zone="z",
                watch=["vehicle"],
                seconds=6,
                text="waiting {duration}",
            ),
        ]
    )
    frame = np.zeros((300, 600, 3), np.uint8)
    # A car stands in the zone for 10 s, then leaves for 50 s.
    for i in range(100):
        det.boxes = [_box(300)]
        pipe.process(frame, i / 10)
    for i in range(100, 600):
        det.boxes = []
        pipe.process(frame, i / 10)
    alerts = [(a.rule, round(a.t, 1), a.text) for a in summary.alerts]
    assert alerts == [
        ("R1", 1.0, "vehicle at the doors"),  # after the 1 s debounce
        ("R2", 6.0, "waiting 6 s"),
    ]
    # The next car comes after the 60 s cooldown: a new R1.
    for i in range(600, 650):
        det.boxes = [_box(300)]
        pipe.process(frame, i / 10)
    assert [a.rule for a in summary.alerts] == ["R1", "R2", "R1"]


def test_rule_schedule_window():
    # Pipeline time 0 is 17:59:50 local; the rule is on from 18:00 to 18:01.
    start = datetime(2000, 1, 1, 17, 59, 50)
    rule = Rule(id="R1", type="enter", zone="z", schedule="18:00-18:01")
    pipe, det, summary = _pipeline([rule], wall=lambda t: start + timedelta(seconds=t))
    frame = np.zeros((300, 600, 3), np.uint8)
    det.boxes = [_box(300)]  # a car stands in the zone the whole time
    for i in range(1500):
        pipe.process(frame, i / 10)
        if i == 50:
            assert pipe.paused == "outside schedule"
        if i == 200:
            assert pipe.paused == ""
    # One alert, at the moment the window opens; the episode ends quietly at
    # 18:01 and does not start again outside the window.
    assert [(a.rule, a.t) for a in summary.alerts] == [("R1", 10.0)]
    assert pipe.paused == "outside schedule"
    # Without a clock the schedule is ignored and the rule fires at once.
    pipe, det, summary = _pipeline([rule])
    det.boxes = [_box(300)]
    for i in range(20):
        pipe.process(frame, i / 10)
    assert [a.t for a in summary.alerts] == [1.0]


def test_crowd_rule_fires_once_and_clears():
    pipe, det, summary = _pipeline(
        [
            Rule(
                id="R7",
                type="crowd",
                zone="z",
                limit=2,
                seconds=3,
                clear_seconds=5,
                smooth_seconds=2,
                clear_id="R8",
                text="{count} people",
                clear_text="back ({count})",
            )
        ]
    )
    frame = np.zeros((300, 600, 3), np.uint8)
    three = [_box(100, 0), _box(300, 0), _box(500, 0)]
    for i in range(100):  # 3 people for 10 s, one flickers out for a moment
        det.boxes = three[:2] if i == 60 else three
        pipe.process(frame, i / 10)
    for i in range(100, 200):  # down to 2 for 10 s
        det.boxes = three[:2]
        pipe.process(frame, i / 10)
    alerts = [(a.rule, round(a.t, 1), a.text, a.clear) for a in summary.alerts]
    # 1 s debounce, 1 s until the 2 s median flips, 3 s hold; the median
    # flips back 1 s after the drop and the all-clear follows 5 s later.
    assert alerts == [
        ("R7", 5.0, "3 people", False),
        ("R8", 16.0, "back (2)", True),
    ]
