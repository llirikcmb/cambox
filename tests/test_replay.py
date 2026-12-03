import json

import cv2
import numpy as np

from cambox.events import EventLog, Summary, fmt_clock
from cambox.rules import Crossing, Stay
from cambox.stream.reader import FileReader


def _write_video(path, frames=60, fps=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(frames):
        img = np.full((48, 64, 3), i * 4 % 256, np.uint8)
        w.write(img)
    w.release()


def test_file_reader_steps_through_the_file_with_stream_time(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video, frames=60, fps=30)
    reader = FileReader(str(video), processing_fps=10)
    assert reader.step == 3 and reader.fps == 10
    frames = list(reader)
    assert len(frames) == 20
    assert [round(t, 2) for t, _ in frames[:4]] == [0.0, 0.1, 0.2, 0.3]
    assert frames[0][1].shape == (48, 64, 3)


def test_event_log_and_summary(tmp_path):
    out = tmp_path / "events.jsonl"
    log = EventLog(out)
    summary = Summary()
    crossing = Crossing("gate", "in", 7, "car", frame=950, t=95.2)
    stay = Stay("rows", 3, "person", start=88.0, end=136.5)
    log.crossing("parking", crossing)
    log.stay("parking", stay)
    log.close()
    summary.crossings.append(crossing)
    summary.stays.append(stay)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["type"] for r in records] == ["crossing", "stay"]
    assert records[1]["seconds"] == 48.5
    report = summary.report(min_stay=30)
    assert "gate: in 1" in report
    assert "01:35.2  in  #7 car" in report
    assert "rows: 1 stays, longest 48 s, 1 of them >= 30 s" in report
    assert fmt_clock(136.5) == "02:16.5"
