"""Local history in SQLite (brief, section 7).

Everything the daily summary needs is written here as it happens:
crossings, finished stays, alerts, one sample per camera per minute with
the measured processing rate (0 while a camera delivers no frames) and one
row per zone per minute with the peak and mean smoothed headcount. The
summary for any day can then be rebuilt with `cambox summary`, and the
history can be exported with any SQLite tool.

One connection, one lock: the camera workers are threads and SQLite
connections must not be shared without one. Writes are tiny and rare, the
lock is never contended for long.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

from cambox.health import HealthEvent
from cambox.rules import Alert, Crossing, Stay

SCHEMA = """
CREATE TABLE IF NOT EXISTS crossings (
    ts TEXT NOT NULL, camera TEXT NOT NULL, line TEXT NOT NULL,
    direction TEXT NOT NULL, track INTEGER, label TEXT);
CREATE TABLE IF NOT EXISTS stays (
    ts TEXT NOT NULL, camera TEXT NOT NULL, zone TEXT NOT NULL,
    track INTEGER, label TEXT, seconds REAL NOT NULL);
CREATE TABLE IF NOT EXISTS alerts (
    ts TEXT NOT NULL, camera TEXT NOT NULL, rule TEXT NOT NULL,
    zone TEXT NOT NULL, text TEXT NOT NULL, track INTEGER, label TEXT,
    seconds REAL, count INTEGER, clear INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS samples (
    ts TEXT NOT NULL, camera TEXT NOT NULL, fps REAL NOT NULL);
CREATE TABLE IF NOT EXISTS headcounts (
    ts TEXT NOT NULL, camera TEXT NOT NULL, zone TEXT NOT NULL,
    peak INTEGER NOT NULL, mean REAL NOT NULL);
CREATE TABLE IF NOT EXISTS summaries (
    day TEXT PRIMARY KEY, sent_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS health (
    ts TEXT NOT NULL, camera TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, started TEXT NOT NULL, last_seen TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS crossings_ts ON crossings (ts);
CREATE INDEX IF NOT EXISTS stays_ts ON stays (ts);
CREATE INDEX IF NOT EXISTS alerts_ts ON alerts (ts);
CREATE INDEX IF NOT EXISTS samples_ts ON samples (ts);
CREATE INDEX IF NOT EXISTS headcounts_ts ON headcounts (ts);
CREATE INDEX IF NOT EXISTS health_ts ON health (ts);
"""


def _iso(when: datetime | None) -> str:
    return (when or datetime.now()).strftime("%Y-%m-%dT%H:%M:%S")


def _day_range(day: date) -> tuple[str, str]:
    start = datetime(day.year, day.month, day.day)
    return _iso(start), _iso(start + timedelta(days=1))


class Store:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def _run(self, sql: str, params: tuple = ()) -> None:
        with self._lock:
            self._db.execute(sql, params)
            self._db.commit()

    def _rows(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    # --- writes -------------------------------------------------------------

    def crossing(self, camera: str, ev: Crossing, when: datetime | None = None) -> None:
        self._run(
            "INSERT INTO crossings VALUES (?,?,?,?,?,?)",
            (_iso(when), camera, ev.line, ev.direction, ev.track_id, ev.label),
        )

    def stay(self, camera: str, stay: Stay, when: datetime | None = None) -> None:
        self._run(
            "INSERT INTO stays VALUES (?,?,?,?,?,?)",
            (_iso(when), camera, stay.zone, stay.track_id, stay.label, stay.seconds),
        )

    def alert(self, camera: str, a: Alert, when: datetime | None = None) -> None:
        self._run(
            "INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                _iso(when),
                camera,
                a.rule,
                a.zone,
                a.text,
                a.track_id,
                a.label,
                a.seconds,
                a.count,
                int(a.clear),
            ),
        )

    def sample(self, camera: str, fps: float, when: datetime | None = None) -> None:
        self._run("INSERT INTO samples VALUES (?,?,?)", (_iso(when), camera, fps))

    def headcount(
        self,
        camera: str,
        zone: str,
        peak: int,
        mean: float,
        when: datetime | None = None,
    ) -> None:
        """One row per minute and zone: peak and mean of the smoothed headcount."""
        self._run(
            "INSERT INTO headcounts VALUES (?,?,?,?,?)",
            (_iso(when), camera, zone, peak, mean),
        )

    def zone_minutes(
        self, day: date, camera: str, zone: str, limit: int
    ) -> tuple[int, int]:
        """(minutes in which the headcount went above `limit`, the day's peak)."""
        a, b = _day_range(day)
        rows = self._rows(
            "SELECT COALESCE(SUM(peak > ?), 0), COALESCE(MAX(peak), 0) FROM headcounts "
            "WHERE ts>=? AND ts<? AND camera=? AND zone=?",
            (limit, a, b, camera, zone),
        )
        return int(rows[0][0]), int(rows[0][1])

    def stay_seconds(
        self, day: date, camera: str, zone: str, min_seconds: float
    ) -> list[float]:
        """Lengths of the zone's stays of at least `min_seconds` that day."""
        a, b = _day_range(day)
        return [
            s
            for (s,) in self._rows(
                "SELECT seconds FROM stays WHERE ts>=? AND ts<? AND camera=? AND zone=? "
                "AND seconds>=? ORDER BY seconds",
                (a, b, camera, zone, min_seconds),
            )
        ]

    def health(self, event: HealthEvent, when: datetime | None = None) -> None:
        self._run(
            "INSERT INTO health VALUES (?,?,?,?)",
            (_iso(when), event.camera, event.kind, event.text),
        )

    def start_run(
        self, when: datetime | None = None
    ) -> tuple[int, tuple[str, str] | None]:
        """Register this run; returns its id and (started, last_seen) of the
        previous run, if any, for the restart message."""
        with self._lock:
            prev = self._db.execute(
                "SELECT started, last_seen FROM runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            cur = self._db.execute(
                "INSERT INTO runs (started, last_seen) VALUES (?,?)",
                (_iso(when), _iso(when)),
            )
            self._db.commit()
            return int(cur.lastrowid), prev

    def heartbeat(self, run_id: int, when: datetime | None = None) -> None:
        self._run("UPDATE runs SET last_seen=? WHERE id=?", (_iso(when), run_id))

    def summary_sent(self, day: date, when: datetime | None = None) -> None:
        self._run(
            "INSERT OR REPLACE INTO summaries VALUES (?,?)",
            (day.isoformat(), _iso(when)),
        )

    def was_summary_sent(self, day: date) -> bool:
        return bool(
            self._rows("SELECT 1 FROM summaries WHERE day=?", (day.isoformat(),))
        )

    # --- reads for one day --------------------------------------------------

    def line_counts(self, day: date) -> list[tuple[str, str, str, int]]:
        """(camera, line, direction, n) for the day."""
        a, b = _day_range(day)
        return self._rows(
            "SELECT camera, line, direction, COUNT(*) FROM crossings "
            "WHERE ts>=? AND ts<? GROUP BY camera, line, direction ORDER BY 1,2,3",
            (a, b),
        )

    def alert_counts(self, day: date) -> list[tuple[str, str, int]]:
        """(camera, rule, n) for the day."""
        a, b = _day_range(day)
        return self._rows(
            "SELECT camera, rule, COUNT(*) FROM alerts WHERE ts>=? AND ts<? "
            "GROUP BY camera, rule ORDER BY 1,2",
            (a, b),
        )

    def health_counts(self, day: date) -> list[tuple[str, str, int]]:
        """(camera, kind, n) for the day."""
        a, b = _day_range(day)
        return self._rows(
            "SELECT camera, kind, COUNT(*) FROM health WHERE ts>=? AND ts<? "
            "GROUP BY camera, kind ORDER BY 1,2",
            (a, b),
        )

    def camera_minutes(self, day: date) -> list[tuple[str, int, int, float]]:
        """(camera, minutes running, minutes without frames, mean fps while
        frames came) for the day, from the per-minute samples."""
        a, b = _day_range(day)
        return self._rows(
            "SELECT camera, COUNT(*), SUM(fps < 0.5), "
            "COALESCE(AVG(CASE WHEN fps >= 0.5 THEN fps END), 0) "
            "FROM samples WHERE ts>=? AND ts<? GROUP BY camera ORDER BY 1",
            (a, b),
        )

    def prune(self, keep_days: float, keep_samples_days: float) -> int:
        """Delete rows older than the retention; returns how many went. The
        freed pages are reused by SQLite, so the file stops growing without
        a VACUUM (which would rewrite the whole file under a lock)."""
        now = datetime.now()
        cutoff = _iso(now - timedelta(days=keep_days))
        cutoff_samples = _iso(now - timedelta(days=keep_samples_days))
        removed = 0
        with self._lock:
            for table, limit in (
                ("crossings", cutoff),
                ("stays", cutoff),
                ("alerts", cutoff),
                ("summaries", cutoff),
                ("health", cutoff),
                ("samples", cutoff_samples),
                ("headcounts", cutoff_samples),
            ):
                col = "day" if table == "summaries" else "ts"
                removed += self._db.execute(
                    f"DELETE FROM {table} WHERE {col} < ?", (limit,)
                ).rowcount
            self._db.commit()
        return removed

    def close(self) -> None:
        with self._lock:
            self._db.close()
