import numpy as np

from cambox.config import TrackerConfig
from cambox.detect import Detections, Track, make_tracker


def _det(boxes, conf=0.9, cls=0):
    xyxy = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    return Detections(
        xyxy=xyxy,
        conf=np.full(len(xyxy), conf, np.float32),
        cls=np.full(len(xyxy), cls, int),
    )


def test_anchor_is_bottom_centre():
    assert Track(1, "person", 0.9, (10, 20, 30, 60)).anchor == (20, 60)


def test_tracker_keeps_id_for_a_moving_box():
    tracker = make_tracker(TrackerConfig(), {0: "person", 2: "car"})
    ids = []
    for step in range(5):
        tracks = tracker.update(_det([[100 + 5 * step, 100, 150 + 5 * step, 200]]))
        assert len(tracks) == 1
        ids.append(tracks[0].id)
    assert len(set(ids)) == 1
    assert tracks[0].label == "person"


def test_tracker_handles_empty_frames():
    tracker = make_tracker(TrackerConfig(), {0: "person"})
    tracker.update(_det([[0, 0, 10, 10]]))
    assert tracker.update(_det([])) == []


def test_input_shape_and_engine_name():
    from cambox.detect.yolo import engine_path, input_shape

    assert input_shape(640, (1080, 1920)) == (384, 640)
    assert input_shape(1280, (1080, 1920)) == (736, 1280)
    assert input_shape(640, (1920, 1080)) == (640, 384)  # portrait camera
    assert input_shape(640, None) == (384, 640)  # 16:9 when unknown
    assert str(engine_path("models/yolo11n.pt", (384, 640))) == (
        "models/yolo11n_384x640_fp16.engine"
    )


def test_ultralytics_telemetry_is_off():
    from ultralytics.utils.events import events

    import cambox.detect.yolo  # noqa: F401

    assert events.enabled is False
