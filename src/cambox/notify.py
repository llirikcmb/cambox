"""Delivery of alerts to a Telegram group.

`TelegramNotifier` owns a queue and one sender thread. Each item is a clip
with a caption (or a plain text message). Sending happens in the background
so a slow or dead connection never stalls the camera loops. When a send
fails the item stays at the head of the queue and the thread retries with a
growing pause, oldest first, so nothing is lost during an outage. If more
than `burst_limit` items are waiting when the connection comes back, they
are collapsed into one summary message plus the `burst_clips` most recent
clips (brief, section 5).

The HTTP part is isolated in `BotApi`; tests substitute it with a fake.

A message that carries `alert_at` (the monotonic time of its alert) gets its
delivery time logged when it is sent: total seconds from the alert to the
Bot API's reply, split into clip (post-roll and encoding, until the message
was queued), queue (waiting behind other messages) and upload. That is the
brief's "under 10 s from the rule firing to the Telegram message" measured
on every alert; `tools/latency.py` collects the numbers.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from cambox.config import Telegram

log = logging.getLogger(__name__)

BACKOFF = (5.0, 15.0, 60.0)


@dataclass
class Message:
    text: str
    video: Path | None = None
    photo: Path | None = None
    alert_at: float | None = None  # time.monotonic() of the alert, if any
    queued_at: float = 0.0


class BotApi:
    """The two Bot API calls we need."""

    def __init__(self, token: str, chat_id: str, timeout: float = 60.0) -> None:
        self._base = f"https://api.telegram.org/bot{token}"
        self.chat_id = chat_id
        self.timeout = timeout

    def send_message(self, text: str) -> None:
        import requests

        r = requests.post(
            f"{self._base}/sendMessage",
            data={"chat_id": self.chat_id, "text": text},
            timeout=self.timeout,
        )
        r.raise_for_status()

    def send_photo(self, path: Path, caption: str) -> None:
        import requests

        with open(path, "rb") as fh:
            r = requests.post(
                f"{self._base}/sendPhoto",
                data={"chat_id": self.chat_id, "caption": caption},
                files={"photo": (path.name, fh, "image/jpeg")},
                timeout=self.timeout,
            )
        r.raise_for_status()

    def send_video(self, path: Path, caption: str) -> None:
        import requests

        with open(path, "rb") as fh:
            r = requests.post(
                f"{self._base}/sendVideo",
                data={
                    "chat_id": self.chat_id,
                    "caption": caption,
                    "supports_streaming": "true",
                },
                files={"video": (path.name, fh, "video/mp4")},
                timeout=self.timeout,
            )
        r.raise_for_status()


class TelegramNotifier:
    def __init__(
        self,
        api: BotApi,
        burst_limit: int = 10,
        burst_clips: int = 3,
        backoff: tuple[float, ...] = BACKOFF,
    ) -> None:
        self.api = api
        self.burst_limit = burst_limit
        self.burst_clips = burst_clips
        self.backoff = backoff
        self._queue: deque[Message] = deque()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.sent = 0
        self.failures = 0
        self.latencies: list[float] = []  # alert -> delivered, s (last 1000)
        self._thread = threading.Thread(target=self._run, name="telegram", daemon=True)
        self._thread.start()

    @classmethod
    def from_env(cls, cfg: Telegram) -> TelegramNotifier | None:
        token = os.environ.get(cfg.bot_token_env)
        chat = os.environ.get(cfg.chat_id_env)
        if not token or not chat:
            log.warning(
                "Telegram disabled: set %s and %s (see .env.example)",
                cfg.bot_token_env,
                cfg.chat_id_env,
            )
            return None
        return cls(BotApi(token, chat), cfg.burst_limit, cfg.burst_clips)

    def send(
        self,
        text: str,
        video: Path | None = None,
        photo: Path | None = None,
        alert_at: float | None = None,
    ) -> None:
        with self._lock:
            self._queue.append(Message(text, video, photo, alert_at, time.monotonic()))
        self._wake.set()

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def close(self, timeout: float = 10.0) -> None:
        """Give the sender a moment to drain the queue, then stop it."""
        deadline = time.monotonic() + timeout
        while self.pending and time.monotonic() < deadline:
            time.sleep(0.1)
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=5)
        if self.pending:
            log.warning("Telegram: %d message(s) not sent at shutdown", self.pending)

    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            with self._lock:
                self._collapse_burst()
                item = self._queue[0] if self._queue else None
            if item is None:
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            t0 = time.monotonic()
            try:
                if item.video is not None:
                    self.api.send_video(item.video, item.text)
                elif item.photo is not None:
                    self.api.send_photo(item.photo, item.text)
                else:
                    self.api.send_message(item.text)
            except Exception as e:  # noqa: BLE001  (any transport error: keep and retry)
                self.failures += 1
                pause = self.backoff[min(attempt, len(self.backoff) - 1)]
                attempt += 1
                log.warning(
                    "Telegram: send failed (%s), %d queued, retry in %.0f s",
                    e,
                    self.pending,
                    pause,
                )
                self._stop.wait(pause)
                continue
            attempt = 0
            self.sent += 1
            what = item.video.name if item.video else "message"
            if item.alert_at is None:
                log.info("Telegram: sent %s", what)
            else:
                now = time.monotonic()
                self.latencies = self.latencies[-999:] + [now - item.alert_at]
                log.info(
                    "Telegram: sent %s, %.1f s after the alert "
                    "(clip %.1f s, queue %.1f s, upload %.1f s)",
                    what,
                    now - item.alert_at,
                    item.queued_at - item.alert_at,
                    t0 - item.queued_at,
                    now - t0,
                )
            with self._lock:
                self._queue.popleft()

    def _collapse_burst(self) -> None:
        """Called with the lock held."""
        if len(self._queue) <= self.burst_limit:
            return
        items = list(self._queue)
        clips = [m for m in items if m.video is not None]
        keep = clips[-self.burst_clips :] if self.burst_clips else []
        lines = [f"{len(items)} alerts queued while Telegram was unreachable:"]
        lines += [m.text.splitlines()[0] for m in items if m not in keep]
        if keep:
            lines.append(f"The {len(keep)} most recent clip(s) follow.")
        self._queue.clear()
        self._queue.append(Message("\n".join(lines)))
        self._queue.extend(keep)
        log.warning(
            "Telegram: %d queued alerts collapsed into a summary and %d clip(s)",
            len(items),
            len(keep),
        )
