"""Docker health check: the running box updates `runs.last_seen` in the
SQLite history every 30 s; the container is healthy while that heartbeat is
less than three minutes old. Exit 0 healthy, 1 unhealthy."""

import json
import os
import sqlite3
import sys
from datetime import datetime

MAX_AGE_S = 180


def main() -> int:
    site = os.environ.get("CAMBOX_SITE", "configs/site.json")
    try:
        with open(site) as fh:
            db = json.load(fh).get("db", "data/cambox.db")
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        row = con.execute(
            "SELECT last_seen FROM runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    except Exception as e:  # noqa: BLE001  (no db yet, locked, unreadable)
        print(f"unhealthy: {e}")
        return 1
    if row is None:
        print("unhealthy: no run registered")
        return 1
    age = (datetime.now() - datetime.fromisoformat(row[0])).total_seconds()
    print(f"heartbeat {age:.0f} s ago")
    return 0 if age < MAX_AGE_S else 1


if __name__ == "__main__":
    sys.exit(main())
