"""The daily summary (brief, section 7): one Telegram message with
yesterday's numbers, sent at a fixed local time, rebuilt from the store.

`build_report` is a pure function of the store and the day, so the same
text comes out of `cambox summary --date` and of the scheduled send.
`ReportScheduler` is a thread that waits for the configured time; a summary
missed because the box was down at that time is sent as soon as the box
comes back, and the store remembers which days were sent so a restart never
sends a day twice.
"""

from __future__ import annotations

import logging
import statistics
import threading
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path

from cambox.config import SiteConfig
from cambox.rules import fmt_duration
from cambox.store import Store

log = logging.getLogger(__name__)


PLURAL = {"person": "people", "vehicle": "vehicles"}


def fmt_hours(minutes: float) -> str:
    return f"{minutes:.0f} min" if minutes < 60 else f"{minutes / 60:.1f} h"


def clips_usage(root: Path) -> tuple[int, int]:
    """(bytes, files) under the clips directory."""
    files = list(root.glob("*/*.mp4")) if root.exists() else []
    return sum(p.stat().st_size for p in files), len(files)


# Stays shorter than this (someone walking through the zone) are left out
# of the stay statistics of the summary.
STAY_MIN_SECONDS = 10.0


def build_report(store: Store, day: date, site: SiteConfig) -> str:
    lines = [f"{site.site_name}: summary for {day.isoformat()}"]
    counts = store.line_counts(day)
    for cam in site.cameras:
        for ln in cam.lines:
            n = {d: c for c_, name, d, c in counts if c_ == cam.id and name == ln.name}
            kinds = "/".join(PLURAL.get(k, k) for k in ln.watch)
            lines.append(
                f"{cam.id} {ln.name}: {n.get(ln.forward, 0)} {ln.forward}, "
                f"{n.get(ln.backward, 0)} {ln.backward} ({kinds})"
            )
    for cam in site.cameras:
        for rule in cam.rules:
            if rule.type != "crowd":
                continue
            over, peak = store.zone_minutes(day, cam.id, rule.zone, rule.limit)
            text = f"{cam.id} {rule.zone}: more than {rule.limit} for {over} min, peak {peak}"
            secs = store.stay_seconds(day, cam.id, rule.zone, STAY_MIN_SECONDS)
            if secs:
                text += (
                    f"; {len(secs)} stays over {STAY_MIN_SECONDS:.0f} s, "
                    f"median {fmt_duration(statistics.median(secs))}, "
                    f"longest {fmt_duration(max(secs))}"
                )
            lines.append(text)
    alerts = store.alert_counts(day)
    if alerts:
        per_cam: dict[str, list[str]] = {}
        for cam, rule, n in alerts:
            per_cam.setdefault(cam, []).append(f"{rule} x{n}")
        lines.append(
            "alerts: " + "; ".join(f"{c} {', '.join(v)}" for c, v in per_cam.items())
        )
    else:
        lines.append("alerts: none")
    health = store.health_counts(day)
    if health:
        per_cam: dict[str, list[str]] = {}
        for cam, kind, n in health:
            per_cam.setdefault(cam, []).append(f"{kind} x{n}")
        lines.append(
            "health: " + "; ".join(f"{c} {', '.join(v)}" for c, v in per_cam.items())
        )
    minutes = store.camera_minutes(day)
    if minutes:
        running = max(m for _, m, _, _ in minutes)
        lines.append(f"box: running {fmt_hours(running)} of 24 h")
        for cam, _, offline, fps in minutes:
            off = f", offline {offline} min" if offline else ""
            lines.append(f"  {cam}: {fps:.1f} fps{off}")
    else:
        lines.append("box: no samples (not running that day)")
    used, files = clips_usage(Path(site.clips.dir))
    lines.append(f"clips on disk: {used / 1e9:.2f} GB in {files} files")
    return "\n".join(lines)


def parse_time(text: str) -> time:
    hh, mm = text.split(":")
    return time(int(hh), int(mm))


def next_run(now: datetime, at: time) -> datetime:
    """The next moment the clock shows `at` (today if still ahead, else tomorrow)."""
    candidate = datetime.combine(now.date(), at)
    return candidate if candidate > now else candidate + timedelta(days=1)


class ReportScheduler(threading.Thread):
    def __init__(
        self,
        store: Store,
        site: SiteConfig,
        send: Callable[[str], None],
        at: time | None = None,
        clock: Callable[[], datetime] = datetime.now,
        run_id: int | None = None,
    ) -> None:
        super().__init__(name="report", daemon=True)
        self.store = store
        self.site = site
        self.send = send
        self.run_id = run_id  # heartbeat target, for the restart message
        self.at = at or parse_time(site.report.at)
        self.clock = clock
        self._stop = threading.Event()
        self.prune()

    def prune(self) -> None:
        removed = self.store.prune(
            self.site.report.keep_days, self.site.report.keep_samples_days
        )
        if removed:
            log.info("history: %d old row(s) removed", removed)

    def due_day(self, now: datetime) -> date | None:
        """Yesterday, if its summary is due and not sent yet."""
        yesterday = now.date() - timedelta(days=1)
        if now.time() >= self.at and not self.store.was_summary_sent(yesterday):
            return yesterday
        return None

    def tick(self) -> bool:
        """Send what is due; returns True if something was sent."""
        now = self.clock()
        day = self.due_day(now)
        if day is None:
            return False
        if not self.store.camera_minutes(day):
            # The box did not run that day at all (first start, long outage):
            # nothing to report, and an empty message would only be noise.
            self.store.summary_sent(day, now)
            log.info("daily summary for %s skipped: no data", day)
            return False
        text = build_report(self.store, day, self.site)
        self.send(text)
        self.store.summary_sent(day, now)
        log.info("daily summary for %s sent", day)
        self.prune()
        return True

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                if self.run_id is not None:
                    self.store.heartbeat(self.run_id)
                self.tick()
            except Exception:  # a bad day must not kill the thread
                log.exception("daily summary failed")
            self._stop.wait(30.0)

    def stop(self) -> None:
        self._stop.set()
