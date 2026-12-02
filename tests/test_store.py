from datetime import date, datetime, time, timedelta

from cambox.config import Camera, Line, Rule, SiteConfig, Zone
from cambox.report import ReportScheduler, build_report, next_run
from cambox.rules import Alert, Crossing, Stay
from cambox.store import Store

_MIN = timedelta(minutes=1)


def _site(tmp_path):
    return SiteConfig(
        site_name="Test",
        clips={"dir": str(tmp_path / "clips")},
        cameras=[
            Camera(
                id="parking",
                rtsp_url="rtsp://x",
                zones=[Zone(name="rows", polygon=[(0, 0), (10, 0), (10, 10)])],
                lines=[Line(name="lot", a=(0, 0), b=(0, 10), watch=["vehicle"])],
            ),
            Camera(
                id="counter",
                rtsp_url="rtsp://y",
                zones=[Zone(name="desk", polygon=[(0, 0), (10, 0), (10, 10)])],
                rules=[Rule(id="R5", type="crowd", zone="desk", limit=2, seconds=30)],
            ),
        ],
    )


def _fill(store: Store, day: datetime):
    store.crossing("parking", Crossing("lot", "in", 1, "car", 0), day)
    store.crossing("parking", Crossing("lot", "in", 2, "truck", 0), day)
    store.crossing("parking", Crossing("lot", "out", 3, "car", 0), day)
    store.stay("parking", Stay("rows", 4, "person", 0, 50), day)
    store.alert("parking", Alert("R4", "parking", "rows", "x", 0, 4, "person", 50), day)
    store.alert("parking", Alert("R4", "parking", "rows", "x", 0, 5, "person", 60), day)
    for minute in range(120):
        fps = 0.0 if minute < 7 else 9.8
        when = day.replace(hour=1, minute=0) + (minute * _MIN)
        store.sample("parking", fps, when)
        # a queue of 3 to 5 for ten minutes, otherwise 0 to 2 at the counter
        store.headcount("counter", "desk", 5 if minute < 10 else 2, 1.5, when)
    for seconds in (5, 20, 30, 40):  # the 5 s one is someone walking past
        store.stay("counter", Stay("desk", 7, "person", 0, seconds), day)


def test_report_counts_only_the_requested_day(tmp_path):
    store = Store(":memory:")
    day = datetime(2026, 11, 29, 10, 0)
    _fill(store, day)
    _fill(store, day + timedelta(days=1))  # next day: must not be counted
    text = build_report(store, date(2026, 11, 29), _site(tmp_path))
    assert "parking lot: 2 in, 1 out (vehicles)" in text
    assert (
        "counter desk: more than 2 for 10 min, peak 5; "
        "3 stays over 10 s, median 30 s, longest 40 s" in text
    )
    assert "alerts: parking R4 x2" in text
    assert "running 2.0 h of 24 h" in text
    assert "parking: 9.8 fps, offline 7 min" in text
    assert "clips on disk: 0.00 GB in 0 files" in text
    empty = build_report(store, date(2026, 11, 27), _site(tmp_path))
    assert "0 in, 0 out" in empty and "alerts: none" in empty
    assert "counter desk: more than 2 for 0 min, peak 0\n" in empty


def test_prune_keeps_recent_rows_only():
    store = Store(":memory:")
    old = datetime.now() - timedelta(days=400)
    recent = datetime.now() - timedelta(days=100)
    today = datetime.now()
    for when in (old, recent, today):
        _fill(store, when)
    removed = store.prune(keep_days=365, keep_samples_days=90)
    # the 400-day-old fill: 3 crossings + 5 stays + 2 alerts + 120 samples
    # + 120 headcounts; the 100-day-old fill: its samples and headcounts only
    assert removed == (3 + 5 + 2 + 120 + 120) + (120 + 120)
    assert store.line_counts(recent.date()) != []
    assert store.camera_minutes(recent.date()) == []
    assert store.camera_minutes(today.date()) != []


def test_next_run():
    at = time(7, 0)
    assert next_run(datetime(2026, 1, 1, 6, 59), at) == datetime(2026, 1, 1, 7, 0)
    assert next_run(datetime(2026, 1, 1, 7, 0), at) == datetime(2026, 1, 2, 7, 0)


def test_scheduler_sends_once_and_catches_up_after_downtime(tmp_path):
    store = Store(":memory:")
    _fill(store, datetime(2026, 11, 29, 10, 0))
    _fill(store, datetime(2026, 11, 30, 10, 0))
    sent = []
    now = [datetime(2026, 11, 30, 6, 59)]
    sched = ReportScheduler(
        store, _site(tmp_path), sent.append, at=time(7, 0), clock=lambda: now[0]
    )
    assert sched.tick() is False  # before 07:00: nothing due
    now[0] = datetime(2026, 11, 30, 9, 30)  # box was down at 07:00, came back later
    assert sched.tick() is True
    assert sched.tick() is False  # same day again: already sent
    assert len(sent) == 1 and "summary for 2026-11-29" in sent[0]
    now[0] = datetime(2026, 12, 1, 7, 0)
    assert sched.tick() is True
    assert "summary for 2026-11-30" in sent[1]
    now[0] = datetime(2026, 12, 2, 7, 0)  # the box did not run on 12-01
    assert sched.tick() is False
    assert len(sent) == 2 and store.was_summary_sent(date(2026, 12, 1))
