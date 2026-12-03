"""RTSP reader: one background thread per camera that keeps the newest frame.

The reader never blocks the processing loop. It decodes every frame the camera
sends (OpenCV with the FFmpeg backend) and overwrites a single slot with the
latest one; the pipeline picks that slot up at its own rate and the frames in
between are dropped. If the stream fails, the reader reconnects after a short
delay and keeps counting the time since the last good frame, which the
offline watchdog will use later.
"""

from __future__ import annotations

import logging
import os
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)

# OpenCV passes these to FFmpeg when the capture is opened. TCP avoids the
# packet loss that UDP shows with 1080p streams on a busy machine.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class RtspReader(threading.Thread):
    def __init__(self, camera_id: str, url: str, reconnect_delay: float = 2.0) -> None:
        super().__init__(name=f"reader-{camera_id}", daemon=True)
        self.camera_id = camera_id
        self.url = url
        self.reconnect_delay = reconnect_delay
        self.connected = False
        self.last_frame_at: float | None = None  # time.monotonic() of the newest frame
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0

    def latest(self) -> tuple[int, np.ndarray | None]:
        """Return (sequence number, frame). The number grows with every new frame."""
        with self._lock:
            return self._seq, self._frame

    def stop(self) -> None:
        self._stopping.set()

    def run(self) -> None:
        while not self._stopping.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                log.warning(
                    "%s: cannot open %s, retry in %.0fs",
                    self.camera_id,
                    self.url,
                    self.reconnect_delay,
                )
                cap.release()
                self._stopping.wait(self.reconnect_delay)
                continue
            log.info("%s: connected to %s", self.camera_id, self.url)
            self.connected = True
            while not self._stopping.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                    self.last_frame_at = time.monotonic()
            cap.release()
            self.connected = False
            if not self._stopping.is_set():
                log.warning(
                    "%s: stream ended, reconnecting in %.0fs",
                    self.camera_id,
                    self.reconnect_delay,
                )
                self._stopping.wait(self.reconnect_delay)


class FileReader:
    """Frames of a video file at the processing rate, with stream time.

    Used by `cambox replay`. Every `step`-th frame of the file is returned
    (step = source fps / processing fps, so a 30 fps file processed at
    10 fps yields every third frame), together with its time in seconds
    from the start of the file. Nothing depends on the wall clock, so a
    replay is repeatable and runs as fast as the GPU allows.
    """

    def __init__(self, path: str, processing_fps: float) -> None:
        self.path = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")
        self.source_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.step = max(1, round(self.source_fps / processing_fps))
        self.fps = self.source_fps / self.step  # effective processing rate
        self.frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration = self.frames / self.source_fps if self.frames else 0.0

    def __iter__(self):
        index = 0
        try:
            while True:
                if not self._cap.grab():
                    break
                if index % self.step == 0:
                    ok, frame = self._cap.retrieve()
                    if ok:
                        yield index / self.source_fps, frame
                index += 1
        finally:
            self._cap.release()
