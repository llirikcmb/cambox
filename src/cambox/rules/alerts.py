"""Alert rules R1-R8 on top of zone occupancy.

A rule turns a per-frame condition ("a watched object is inside", "someone
has been inside for 45 s", "more than 6 inside") into episodes. `Episode`
is the small state machine that implements the brief's rule behaviour:

- hold: the condition must stay true for `hold` seconds before the episode
  starts (0 for enter and dwell rules, the sustain time for crowd rules);
- release: the episode ends when the condition has been false for
  `release` seconds, so flicker does not produce new episodes;
- cooldown: after an alert the rule is silent for `cooldown` seconds, a new
  episode in that time starts without an alert.

An `Alert` is produced at the start of an episode and, for crowd rules,
also at its end (the all-clear, R8). Delivery (Telegram) is someone else's
job; here an alert is a plain record.

A rule with a `schedule` is evaluated only inside its daily window of local
time; outside it the condition counts as false, so an episode that is open
when the window closes ends quietly, and one that would start waits for the
window to open (the enter rule then fires at opening time if the object is
still there).
"""

from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import time

from cambox.config import Alerting, Rule, in_window
from cambox.detect import Track
from cambox.rules.zones import ZoneOccupancy


@dataclass(frozen=True)
class Alert:
    rule: str  # R1, R2, ...
    camera: str
    zone: str
    text: str
    t: float
    track_id: int | None = None
    label: str | None = None
    seconds: float | None = None  # measured dwell (dwell rules)
    count: int | None = None  # headcount (crowd rules)
    clear: bool = False  # all-clear rather than an alarm


def fmt_duration(seconds: float) -> str:
    """45 -> '45 s', 60 -> '1 min', 90 -> '1.5 min'."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes = seconds / 60
    return (
        f"{minutes:.0f} min"
        if abs(minutes - round(minutes)) < 0.05
        else f"{minutes:.1f} min"
    )


class Episode:
    def __init__(self, hold: float, release: float, cooldown: float) -> None:
        self.hold = hold
        self.release = release
        self.cooldown = cooldown
        self.active = False
        self.true_since: float | None = None
        self.false_since: float | None = None
        self.last_alert: float | None = None

    def update(self, condition: bool, now: float) -> str | None:
        """Feed the condition for time `now`; returns "start", "silent"
        (started inside the cooldown) or "end" on a transition, else None."""
        if condition:
            self.false_since = None
            if self.true_since is None:
                self.true_since = now
            if not self.active and now - self.true_since >= self.hold:
                self.active = True
                if (
                    self.last_alert is not None
                    and now - self.last_alert < self.cooldown
                ):
                    return "silent"
                self.last_alert = now
                return "start"
            return None
        self.true_since = None
        if self.active:
            if self.false_since is None:
                self.false_since = now
            if now - self.false_since >= self.release:
                self.active = False
                self.false_since = None
                return "end"
        return None


class ZoneRule:
    """One configured rule evaluated against one zone's occupancy."""

    def __init__(
        self, cfg: Rule, camera: str, occupancy: ZoneOccupancy, defaults: Alerting
    ) -> None:
        self.cfg = cfg
        self.camera = camera
        self.occ = occupancy
        self.watch = cfg.watch or occupancy.zone.watch
        self.debounce = _pick(cfg.debounce_seconds, defaults.debounce_seconds)
        hold = cfg.seconds if cfg.type == "crowd" else 0.0
        release = (
            cfg.clear_seconds
            if cfg.type == "crowd"
            else _pick(cfg.release_seconds, defaults.release_seconds)
        )
        self.episode = Episode(
            hold, release, _pick(cfg.cooldown_seconds, defaults.cooldown_seconds)
        )
        self.suppressed = 0  # episodes that started inside the cooldown
        self._counts: deque[tuple[float, int]] = deque()  # crowd: (t, headcount)
        self.window = cfg.window
        self.off_schedule = False

    @property
    def active(self) -> bool:
        return self.episode.active

    def update(
        self, now: float, age: Callable[[int], float], local: time | None = None
    ) -> list[Alert]:
        """Evaluate the rule at pipeline time `now`; `local` is the wall clock
        of that moment, needed only by rules with a schedule (without it they
        are treated as always on)."""
        self.off_schedule = (
            self.window is not None
            and local is not None
            and not in_window(local, *self.window)
        )
        if self.off_schedule:
            self.episode.update(False, now)
            self._counts.clear()
            return []
        tracks = [
            t
            for t in self.occ.inside
            if t.kind in self.watch and age(t.id) >= self.debounce
        ]
        subject: Track | None = None
        seconds: float | None = None
        count: int | None = None
        if self.cfg.type == "enter":
            condition = bool(tracks)
            if tracks:
                subject = max(tracks, key=lambda t: age(t.id))
        elif self.cfg.type == "dwell":
            over = [
                (self.occ.dwell(t.id, now), t)
                for t in tracks
                if self.occ.dwell(t.id, now) >= self.cfg.seconds
            ]
            condition = bool(over)
            if over:
                seconds, subject = max(over, key=lambda p: p[0])
        else:
            count = self._smoothed(len(tracks), now)
            condition = count > self.cfg.limit
        result = self.episode.update(condition, now)
        if result == "silent":
            self.suppressed += 1
            return []
        if result == "start":
            return [self._alert(now, subject, seconds, count)]
        if result == "end" and self.cfg.type == "crowd":
            return [self._alert(now, None, None, count, clear=True)]
        return []

    def _smoothed(self, count: int, now: float) -> int:
        """Median headcount over the last `smooth_seconds`."""
        self._counts.append((now, count))
        while now - self._counts[0][0] > self.cfg.smooth_seconds:
            self._counts.popleft()
        return int(statistics.median(c for _, c in self._counts))

    def _alert(
        self,
        now: float,
        subject: Track | None,
        seconds: float | None,
        count: int | None,
        clear: bool = False,
    ) -> Alert:
        cfg = self.cfg
        fields = {
            "camera": self.camera,
            "zone": cfg.zone,
            "kind": subject.kind if subject else "",
            "label": subject.label if subject else "",
            "duration": fmt_duration(seconds) if seconds is not None else "",
            "count": count if count is not None else "",
        }
        if clear:
            template = cfg.clear_text or "{camera}: {zone} back to normal ({count})"
        elif cfg.type == "enter":
            template = cfg.text or "{camera}: {kind} in {zone}"
        elif cfg.type == "dwell":
            template = cfg.text or "{camera}: {kind} in {zone} for {duration}"
        else:
            template = cfg.text or "{camera}: {count} in {zone}, over the limit"
        return Alert(
            rule=(cfg.clear_id or cfg.id) if clear else cfg.id,
            camera=self.camera,
            zone=cfg.zone,
            text=template.format_map(fields),
            t=now,
            track_id=subject.id if subject else None,
            label=subject.label if subject else None,
            seconds=seconds,
            count=count,
            clear=clear,
        )


def _pick(value: float | None, default: float) -> float:
    return default if value is None else value
