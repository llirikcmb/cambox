"""The pipeline against a scripted detector: no model, no GPU.

`FakeDetector` satisfies the `Detector` protocol and returns whatever boxes
the test puts in for the current frame; the real ByteTrack and the real
rules run on top of it.
"""

import numpy as np

from cambox.app import Pipeline
from cambox.config import Camera, Line, TrackerConfig, Zone
from cambox.detect import Detections, make_tracker
from cambox.events import EventLog, Summary


class FakeDetector:
    def __init__(self) -> None:
        self.names = {0: "person", 2: "car"}
        self.boxes: list[tuple[int, int, int, int, int]] = []  # x1 y1 x2 y2 cls

    def warmup(self, imgsz=None) -> None:
        pass

    def detect(self, frame, imgsz=None) -> Detections:
        arr = np.array(self.boxes, dtype=np.float32).reshape(-1, 5)
        return Detections(
            xyxy=arr[:, :4],
            conf=np.full(len(arr), 0.9, np.float32),
            cls=arr[:, 4].astype(int),
        )


def test_pipeline_counts_a_crossing_and_a_stay():
    camera = Camera(
        id="cam",
        rtsp_url="rtsp://x",
        zones=[Zone(name="z", polygon=[(0, 0), (300, 0), (300, 300), (0, 300)])],
        lines=[Line(name="l", a=(400, 0), b=(400, 300), watch=["vehicle"])],
    )
    detector = FakeDetector()
    summary = Summary()
    pipe = Pipeline(
        camera,
        detector,
        make_tracker(TrackerConfig(), detector.names),
        EventLog(None),
        summary,
    )
    frame = np.zeros((300, 600, 3), np.uint8)
    # A person stands in the zone for 5 s while a car drives left to right over the line.
    for i in range(50):
        x = 300 + i * 5
        detector.boxes = [(100, 100, 140, 200, 0), (x - 30, 150, x + 30, 250, 2)]
        pipe.process(frame, i / 10)
    # The person leaves; the stay is reported after grace + handover time.
    for i in range(50, 150):
        detector.boxes = []
        pipe.process(frame, i / 10)
    assert [(c.line, c.direction, c.label) for c in summary.crossings] == [
        ("l", "in", "car")
    ]
    assert len(summary.stays) == 1
    assert summary.stays[0].label == "person"
    assert 4.5 <= summary.stays[0].seconds <= 5.0


def test_pipeline_smooths_headcounts_and_keeps_the_peak():
    camera = Camera(
        id="cam",
        rtsp_url="rtsp://x",
        zones=[Zone(name="z", polygon=[(0, 0), (300, 0), (300, 300), (0, 300)])],
    )
    detector = FakeDetector()
    summary = Summary()
    pipe = Pipeline(
        camera,
        detector,
        make_tracker(TrackerConfig(), detector.names),
        EventLog(None),
        summary,
    )
    frame = np.zeros((300, 600, 3), np.uint8)
    # One person for 5 s at 10 fps; a second one joins at 2.5 s. The 3 s
    # median reports 2 only from about 4.0 s on.
    for i in range(50):
        detector.boxes = [(100, 100, 140, 200, 0)]
        if i >= 25:
            detector.boxes.append((200, 100, 240, 200, 0))
        pipe.process(frame, i / 10)
    peak, at = summary.peaks["z"]
    assert peak == 2 and 3.8 <= at <= 4.2
    ((zone_peak, mean),) = pipe.headcounts.take().values()
    assert zone_peak == 2 and 1.0 < mean < 1.4
    assert pipe.headcounts.take() == {}  # nothing since the last call


class FakeFaces:
    def __init__(self) -> None:
        self.scores: dict[int, float] = {}

    def warmup(self, imgsz=None, frame_hw=None) -> None:
        pass

    def score(self, frame, tracks, imgsz=None) -> dict[int, float]:
        return {t.id: self.scores.get(t.id, 0.0) for t in tracks}


def test_pipeline_counts_only_faces_turned_to_the_camera():
    camera = Camera(
        id="cam",
        rtsp_url="rtsp://x",
        zones=[
            Zone(
                name="desk",
                polygon=[(0, 0), (300, 0), (300, 300), (0, 300)],
                facing_camera=True,
            )
        ],
    )
    detector = FakeDetector()
    faces = FakeFaces()
    pipe = Pipeline(
        camera,
        detector,
        make_tracker(TrackerConfig(), detector.names),
        EventLog(None),
        Summary(),
        faces=faces,
    )
    frame = np.zeros((300, 600, 3), np.uint8)
    detector.boxes = [(100, 100, 140, 200, 0), (200, 100, 240, 200, 0)]
    for i in range(30):
        pipe.process(frame, i / 10)
        # the tracker numbers the two boxes 1 and 2 on the first frame
        faces.scores = {1: 0.95, 2: 0.05}
    assert [t.id for t in pipe.zones[0].inside] == [1]
    assert pipe.facing == {1}
