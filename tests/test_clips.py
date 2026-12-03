import os
import time
from pathlib import Path

import cv2
import numpy as np

from cambox.clips import ClipRecorder, prune_clips
from cambox.config import Camera, Clips, Zone
from cambox.detect import Track
from cambox.rules import Alert


def _camera():
    return Camera(
        id="cam",
        rtsp_url="rtsp://x",
        zones=[Zone(name="z", polygon=[(0, 0), (600, 0), (600, 300), (0, 300)])],
    )


def test_clip_covers_pre_and_post_roll(tmp_path):
    got = []
    rec = ClipRecorder(
        _camera(),
        Clips(dir=str(tmp_path), pre_seconds=2, post_seconds=3, max_width=320),
        fps=10,
        stamp=lambda t: f"{t:05.1f}",
        on_clip=lambda alert, path: got.append((alert, path)),
    )
    frame = np.zeros((300, 600, 3), np.uint8)
    track = Track(7, "car", 0.9, (100, 100, 200, 200))
    alert = Alert("R1", "cam", "z", "car in z", t=5.0, track_id=7, label="car")
    for i in range(100):  # 0.0 .. 9.9 s
        t = i / 10
        rec.push(t, frame, [track])
        if t == 5.0:
            rec.trigger(alert)
    assert len(got) == 1
    _, path = got[0]
    assert path == tmp_path / "cam" / "005.0_R1.mp4"
    cap = cv2.VideoCapture(str(path))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 320  # downscaled
    assert 49 <= frames <= 52  # 2 s before + 3 s after at 10 fps


def test_flush_finishes_a_pending_clip(tmp_path):
    got = []
    rec = ClipRecorder(
        _camera(),
        Clips(dir=str(tmp_path), max_width=320),
        fps=10,
        stamp=lambda t: "x",
        on_clip=lambda a, p: got.append(p),
    )
    frame = np.zeros((300, 600, 3), np.uint8)
    for i in range(30):
        rec.push(i / 10, frame, [])
    rec.trigger(Alert("R7", "cam", "z", "crowd", t=2.9, count=3))
    rec.push(3.0, frame, [])
    assert got == []
    rec.flush()
    assert len(got) == 1 and got[0].exists()


def test_prune_by_age_and_size(tmp_path):
    cam = tmp_path / "cam"
    cam.mkdir()
    old = cam / "old.mp4"
    old.write_bytes(b"x" * 10)
    week_ago = time.time() - 8 * 86400
    os.utime(old, (week_ago, week_ago))
    big = [cam / f"b{i}.mp4" for i in range(5)]
    for i, p in enumerate(big):
        p.write_bytes(b"x" * 100)
        os.utime(p, (time.time() - 100 + i, time.time() - 100 + i))
    removed = prune_clips(Path(tmp_path), keep_days=7, max_bytes=250)
    assert removed == 4  # the old one and the three oldest big ones
    assert sorted(p.name for p in cam.iterdir()) == ["b3.mp4", "b4.mp4"]
