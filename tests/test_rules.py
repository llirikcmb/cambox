import pytest

from cambox.config import Line, Zone
from cambox.detect import Track
from cambox.rules import FaceMemory, LineCounter, ZoneOccupancy


def _track(tid, x, y, w=20, h=40):
    # anchor (bottom centre) lands exactly on (x, y)
    return Track(tid, "car", 0.9, (x - w // 2, y - h, x + w // 2, y))


# Vertical line from (100, 0) to (100, 100); forward (arrow) points to +x,
# so moving left-to-right is "in" and right-to-left is "out".
LINE = Line(name="gate", a=(100, 0), b=(100, 100), forward="in", backward="out")


def test_forward_and_backward_crossings():
    c = LineCounter(LINE)
    assert c.update([_track(1, 90, 50)], now=0.0) == []
    events = c.update([_track(1, 110, 50)], now=0.1)
    assert [e.direction for e in events] == ["in"]
    events = c.update([_track(1, 85, 50)], now=10.0)  # after the cooldown
    assert [e.direction for e in events] == ["out"]
    assert c.counts == {"in": 1, "out": 1}


def test_passing_beyond_the_segment_end_is_not_counted():
    c = LineCounter(LINE)
    c.update([_track(1, 90, 150)])
    assert c.update([_track(1, 110, 150)]) == []
    assert c.counts == {"in": 0, "out": 0}


def test_reappearing_track_after_long_gap_does_not_count():
    c = LineCounter(LINE, max_gap=3)
    c.update([_track(1, 90, 50)])
    for _ in range(4):
        c.update([])
    assert c.update([_track(1, 110, 50)]) == []


def test_zone_occupancy_uses_anchor():
    z = ZoneOccupancy(Zone(name="z", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)]))
    inside = z.update([_track(1, 50, 50), _track(2, 50, 150), _track(3, 150, 50)])
    assert [t.id for t in inside] == [1]


def test_zone_centre_anchor_and_minimum_box_size():
    z = ZoneOccupancy(
        Zone(
            name="desk",
            polygon=[(0, 0), (100, 0), (100, 100), (0, 100)],
            anchor="centre",
            min_width=30,
            min_height=60,
        )
    )
    cut_by_counter = Track(
        1, "person", 0.9, (30, 40, 70, 140)
    )  # bottom outside, centre in
    far_behind = Track(2, "person", 0.9, (40, 20, 60, 60))  # centre in, box small
    inside = z.update([cut_by_counter, far_behind], now=0.0)
    assert [t.id for t in inside] == [1]


def test_zone_max_dwell_stops_counting_but_keeps_the_timer():
    z = ZoneOccupancy(
        Zone(
            name="desk",
            polygon=[(0, 0), (100, 0), (100, 100), (0, 100)],
            watch=["person"],
            max_dwell_seconds=10,
        )
    )
    seated = Track(1, "person", 0.9, (40, 10, 60, 50))
    assert [t.id for t in z.update([seated], now=0.0)] == [1]
    assert [t.id for t in z.update([seated], now=9.0)] == [1]
    assert z.update([seated], now=11.0) == []  # over the limit: no longer counted
    z.update([], now=12.0)
    assert (
        z.update([seated], now=13.0) == []
    )  # a short drop-out does not make a newcomer
    assert z.dwell(1, now=13.0) == 13.0
    z.update([], now=30.0)
    assert [(s.track_id, s.seconds) for s in z.finished] == [(1, 13.0)]


def test_face_memory_smooths_scores_and_forgets_old_tracks():
    m = FaceMemory(threshold=0.5, window=3.0)
    # 10 fps. #1 faces the camera, #2 sits with their back to it.
    for i in range(20):
        facing = m.update({1: 0.9, 2: 0.1}, now=i / 10)
    assert facing == {1}
    # #1 looks down at the counter for a second: a minority of the window,
    # the median keeps them in.
    for i in range(20, 30):
        facing = m.update({1: 0.2, 2: 0.1}, now=i / 10)
    assert facing == {1}
    # ... but not when it lasts longer than half the window.
    for i in range(30, 50):
        facing = m.update({1: 0.2, 2: 0.1}, now=i / 10)
    assert facing == set()
    # #2 turns round; a frame the pose model misses keeps the history.
    for i in range(50, 80):
        facing = m.update({2: 0.95} if i % 5 else {}, now=i / 10)
    assert facing == {2}
    assert m.update({}, now=20.0) == set()  # older than the window: forgotten


def test_zone_facing_camera_filters_by_the_facing_set():
    zone = Zone(
        name="desk",
        polygon=[(0, 0), (100, 0), (100, 100), (0, 100)],
        watch=["person"],
        facing_camera=True,
    )
    z = ZoneOccupancy(zone)
    a = Track(1, "person", 0.9, (20, 10, 40, 50))
    b = Track(2, "person", 0.9, (60, 10, 80, 50))
    assert [t.id for t in z.update([a, b], now=0.0, facing={1})] == [1]
    assert [t.id for t in z.update([a, b], now=0.2, facing=None)] == [1, 2]  # no scorer
    plain = ZoneOccupancy(zone.model_copy(update={"facing_camera": False}))
    assert [t.id for t in plain.update([a, b], now=0.0, facing={1})] == [1, 2]


def test_zone_watch_filters_kinds_and_reports_finished_stays():
    z = ZoneOccupancy(
        Zone(
            name="z", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)], watch=["person"]
        )
    )
    person = Track(1, "person", 0.9, (40, 10, 60, 50))
    assert [t.id for t in z.update([person, _track(2, 50, 50)], now=0.0)] == [
        1
    ]  # the car is ignored
    z.update([person], now=5.0)
    z.update([], now=7.0)  # longer than grace: track parked as lost
    assert z.finished == []
    z.update([], now=11.0)  # handover window over: stay finished
    assert [(s.track_id, s.seconds) for s in z.finished] == [(1, 5.0)]


def _square(**kw):
    return Zone(
        name="z",
        polygon=[(0, 0), (400, 0), (400, 400), (0, 400)],
        watch=["person"],
        **kw,
    )


def _person(tid, x, y):
    return Track(tid, "person", 0.9, (x - 10, y - 40, x + 10, y))


def test_new_track_near_a_lost_one_inherits_the_timer():
    z = ZoneOccupancy(_square(handover_seconds=5.0, handover_px=100))
    t = 0.0
    while t < 10.0:  # person 1 stands 10 s, then vanishes behind a car
        z.update([_person(1, 200, 200)], now=t)
        t += 0.1
    while t < 13.0:
        z.update([], now=t)
        t += 0.1
    z.update([_person(2, 260, 210)], now=t)  # 3 s later, 60 px away, new id
    assert z.dwell(2, now=t) == pytest.approx(13.0, abs=0.2)
    assert z.handovers == [(1, 2, pytest.approx(13.0, abs=0.2))]
    assert z.finished == []


def test_no_handover_when_too_far_or_too_late():
    z = ZoneOccupancy(_square(handover_seconds=5.0, handover_px=100))
    z.update([_person(1, 200, 200)], now=0.0)
    z.update([], now=3.0)
    z.update([_person(2, 390, 200)], now=3.1)  # 190 px away: a different person
    assert z.dwell(2, now=3.1) == 0.0
    z.update([_person(2, 390, 200)], now=9.0)  # window over: stay of #1 reported
    assert [s.track_id for s in z.finished] == [1]


def test_zone_dwell_survives_short_absence_and_resets_after_long_one():
    z = ZoneOccupancy(
        Zone(name="z", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)]), grace=1.5
    )
    t = 10.0
    for _ in range(101):  # 10 s inside at 10 updates per second
        z.update([_track(1, 50, 50)], now=t)
        t += 0.1
    assert z.dwell(1, now=20.0) == pytest.approx(10.0)
    for _ in range(10):  # 1 s outside: shorter than grace, timer kept
        z.update([], now=t)
        t += 0.1
    z.update([_track(1, 50, 50)], now=t)
    assert z.dwell(1, now=t) == pytest.approx(11.1)
    for _ in range(20):  # 2 s outside: longer than grace, but the same spot
        z.update([], now=t)  # within the handover window: timer inherited
        t += 0.1
    z.update([_track(1, 50, 50)], now=t)
    assert z.dwell(1, now=t) == pytest.approx(13.1)
    for _ in range(70):  # 7 s outside: beyond the handover window, timer dropped
        z.update([], now=t)
        t += 0.1
    z.update([_track(1, 50, 50)], now=t)
    assert z.dwell(1, now=t) == 0.0
    assert z.dwells(now=t + 1.0) == {1: pytest.approx(1.0)}


def test_line_watch_and_cooldown():
    line = Line(
        name="gate", a=(100, 0), b=(100, 100), watch=["vehicle"], cooldown_seconds=3.0
    )
    c = LineCounter(line)
    walker = Track(9, "person", 0.9, (80, 10, 100, 50))
    c.update([walker], now=0.0)
    walker2 = Track(9, "person", 0.9, (100, 10, 120, 50))
    assert c.update([walker2], now=0.1) == []  # people are not counted on this line
    c.update([_track(1, 95, 50)], now=1.0)
    assert [e.direction for e in c.update([_track(1, 105, 50)], now=1.1)] == ["in"]
    assert c.update([_track(1, 95, 50)], now=1.2) == []  # jitter back: ignored
    assert c.update([_track(1, 105, 50)], now=1.3) == []
    assert c.counts == {"in": 1, "out": 0}
    c.update([_track(1, 95, 50)], now=5.0)  # well after the cooldown: a real exit
    assert c.counts == {"in": 1, "out": 1}
