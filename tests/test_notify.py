import time
from pathlib import Path

from cambox.notify import TelegramNotifier


class FakeApi:
    def __init__(self, fail_first: int = 0) -> None:
        self.fail_first = fail_first
        self.calls: list[tuple[str, str]] = []

    def send_message(self, text: str) -> None:
        self._maybe_fail()
        self.calls.append(("text", text))

    def send_video(self, path: Path, caption: str) -> None:
        self._maybe_fail()
        self.calls.append(("video", caption))

    def _maybe_fail(self) -> None:
        if self.fail_first > 0:
            self.fail_first -= 1
            raise ConnectionError("offline")


def _wait(pred, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not pred() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pred()


def test_retries_in_order_after_failures():
    api = FakeApi(fail_first=2)
    n = TelegramNotifier(api, backoff=(0.05,))
    n.send("first", Path("a.mp4"))
    n.send("second")
    _wait(lambda: n.sent == 2)
    n.close()
    assert api.calls == [("video", "first"), ("text", "second")]
    assert n.failures == 2


def test_delivery_time_is_measured_from_the_alert():
    api = FakeApi()
    n = TelegramNotifier(api)
    n.send("plain")  # no alert time: nothing measured
    n.send("alert\ncam", Path("a.mp4"), alert_at=time.monotonic() - 3.0)
    _wait(lambda: n.sent == 2)
    n.close()
    assert len(n.latencies) == 1
    assert 3.0 <= n.latencies[0] < 4.0


def test_burst_collapses_into_summary_and_last_clips():
    api = FakeApi(fail_first=1)  # one failure so that the queue builds up
    n = TelegramNotifier(api, burst_limit=5, burst_clips=2, backoff=(0.3,))
    for i in range(8):
        n.send(f"alert {i}\ncam", Path(f"{i}.mp4"))
    _wait(lambda: n.pending == 0)
    n.close()
    kinds = [k for k, _ in api.calls]
    assert kinds == ["text", "video", "video"]
    summary = api.calls[0][1]
    assert summary.startswith("8 alerts queued")
    assert "alert 5" in summary and "alert 6" not in summary
    assert [c for _, c in api.calls[1:]] == ["alert 6\ncam", "alert 7\ncam"]
