"""Where debug frames go: an RTSP publish to MediaMTX or an mp4 file.

Both sinks pipe raw BGR frames into an ffmpeg subprocess, which does the
encoding. This keeps OpenCV free of codec dependencies and lets us tune the
encoder with ordinary ffmpeg flags. A sink is created on the first frame,
because ffmpeg needs the frame size up front.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


class FfmpegSink:
    """Base: feed frames of a fixed size to `ffmpeg ... -i - <output args>`."""

    def __init__(
        self, name: str, width: int, height: int, fps: float, output_args: list[str]
    ) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found in PATH")
        self.name = name
        self.width = width
        self.height = height
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
            *output_args,
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.alive = True

    def write(self, frame: np.ndarray) -> None:
        if not self.alive or self._proc.stdin is None:
            return
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(
                frame, (self.width, self.height), interpolation=cv2.INTER_AREA
            )
        try:
            self._proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            log.error(
                "%s: ffmpeg exited (code %s), sink disabled",
                self.name,
                self._proc.poll(),
            )
            self.alive = False

    def close(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self.alive = False


class StreamSink(FfmpegSink):
    """Publish to MediaMTX, e.g. rtsp://localhost:8554/debug/yard.

    Frames are downscaled to `max_width` to keep CPU encoding cheap; the
    encoder is tuned for latency, not for quality.
    """

    def __init__(
        self, url: str, width: int, height: int, fps: float, max_width: int = 1280
    ) -> None:
        if width > max_width:
            height = round(height * max_width / width / 2) * 2
            width = max_width
        output_args = [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-g",
            f"{int(fps * 2)}",
            "-b:v",
            "2M",
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            url,
        ]
        super().__init__(url, width, height, fps, output_args)


class FileSink(FfmpegSink):
    """Write an mp4 at full resolution, for demo videos and offline review."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        output_args = [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(path),
        ]
        super().__init__(str(path), width, height, fps, output_args)
