"""Event output shared by live runs and replays.

`EventLog` appends one JSON object per line to a file (crossings, finished
stays and alerts, with the stream time `t` and, for live runs, the
wall-clock time). `Summary` accumulates the same events in memory and renders the
report printed at the end of a replay. Both are deliberately plain so that
two runs can be diffed.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from cambox.health import HealthEvent
from cambox.rules import Alert, Crossing, Stay
from cambox.store import Store


def fmt_clock(t: float) -> str:
    """Stream time as mm:ss.s."""
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


class EventLog:
    """Writes each event to a JSONL file (if `path`) and to the SQLite store
    (if `store`); either may be absent."""

    def __init__(
        self,
        path: Path | None,
        wall_clock: bool = False,
        store: Store | None = None,
    ) -> None:
        self.path = path
        self.wall_clock = wall_clock
        self.store = store
        self._fh = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(path, "w")  # noqa: SIM115  (lives as long as the run)

    def _write(self, record: dict) -> None:
        if self._fh is None:
            return
        if self.wall_clock:
            record["wall"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def crossing(self, camera: str, ev: Crossing) -> None:
        if self.store is not None:
            self.store.crossing(camera, ev)
        self._write(
            {
                "t": round(ev.t, 2),
                "camera": camera,
                "type": "crossing",
                "line": ev.line,
                "direction": ev.direction,
                "track": ev.track_id,
                "label": ev.label,
            }
        )

    def stay(self, camera: str, stay: Stay) -> None:
        if self.store is not None:
            self.store.stay(camera, stay)
        self._write(
            {
                "t": round(stay.end, 2),
                "camera": camera,
                "type": "stay",
                "zone": stay.zone,
                "track": stay.track_id,
                "label": stay.label,
                "start": round(stay.start, 2),
                "seconds": round(stay.seconds, 1),
            }
        )

    def alert(self, camera: str, alert: Alert) -> None:
        if self.store is not None:
            self.store.alert(camera, alert)
        self._write(
            {
                "t": round(alert.t, 2),
                "camera": camera,
                "type": "alert",
                "rule": alert.rule,
                "zone": alert.zone,
                "text": alert.text,
                "track": alert.track_id,
                "label": alert.label,
                "seconds": None if alert.seconds is None else round(alert.seconds, 1),
                "count": alert.count,
                "clear": alert.clear,
            }
        )

    def health(self, event: HealthEvent) -> None:
        if self.store is not None:
            self.store.health(event)
        self._write(
            {
                "t": round(event.t, 2),
                "camera": event.camera,
                "type": "health",
                "kind": event.kind,
                "text": event.text,
            }
        )

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


@dataclass
class Summary:
    crossings: list[Crossing] = field(default_factory=list)
    stays: list[Stay] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    health: list[HealthEvent] = field(default_factory=list)
    peaks: dict[str, tuple[int, float]] = field(default_factory=dict)  # zone -> (n, t)

    def report(self, min_stay: float = 10.0) -> str:
        out: list[str] = []
        out.append("alerts:" if self.alerts else "alerts: none")
        for a in self.alerts:
            who = f"  #{a.track_id}" if a.track_id is not None else ""
            out.append(f"  {fmt_clock(a.t)}  {a.rule}  {a.text}{who}")
        if self.health:
            out.append("health:")
            for h in self.health:
                out.append(f"  {fmt_clock(h.t)}  {h.kind}  {h.text}")
        counts = Counter((c.line, c.direction) for c in self.crossings)
        lines = sorted({c.line for c in self.crossings})
        out.append("lines:" if lines else "lines: no crossings")
        for line in lines:
            per_dir = ", ".join(
                f"{d} {n}" for (ln, d), n in sorted(counts.items()) if ln == line
            )
            out.append(f"  {line}: {per_dir}")
            for c in self.crossings:
                if c.line == line:
                    out.append(
                        f"    {fmt_clock(c.t)}  {c.direction}  #{c.track_id} {c.label}"
                    )
        zones = sorted(
            {s.zone for s in self.stays} | {z for z, (n, _) in self.peaks.items() if n}
        )
        out.append("stays:" if zones else "stays: none")
        for zone in zones:
            stays = sorted(
                (s for s in self.stays if s.zone == zone), key=lambda s: -s.seconds
            )
            longest = stays[0].seconds if stays else 0
            long_ones = [s for s in stays if s.seconds >= min_stay]
            peak = self.peaks.get(zone)
            at = f", peak {peak[0]} at {fmt_clock(peak[1])}" if peak and peak[0] else ""
            out.append(
                f"  {zone}: {len(stays)} stays, longest {longest:.0f} s, {len(long_ones)} of them >= {min_stay:.0f} s{at}"
            )
            for s in long_ones[:15]:
                out.append(
                    f"    {fmt_clock(s.start)}-{fmt_clock(s.end)}  {s.seconds:4.0f} s  #{s.track_id} {s.label}"
                )
        return "\n".join(out)
