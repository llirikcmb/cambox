#!/usr/bin/env python3
"""Alert-to-Telegram delivery time (brief, section 8: under 10 s).

    uv run tools/latency.py [--minutes 15] [--site configs/latency.json]

Runs `cambox run` on configs/latency.json for the given time: one camera on
the `yard_burst` stream, a 40 s loop of the van arriving in the yard, with
R1 set to fire on every arrival (cooldown 0, release 5 s). Telegram must be
configured in .env, the clips really go to the group. The notifier logs
every delivery as "sent ..., 5.1 s after the alert (clip 3.4 s, queue
0.1 s, upload 1.6 s)"; this script collects those lines, saves the log to
data/latency/<start>.log and prints the count, median, p95 and maximum of
the total and the median of each part.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(
    r"sent (\S+), ([\d.]+) s after the alert "
    r"\(clip ([\d.]+) s, queue ([\d.]+) s, upload ([\d.]+) s\)"
)


def p95(xs: list[float]) -> float:
    return sorted(xs)[max(0, round(0.95 * len(xs)) - 1)]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--site", default="configs/latency.json")
    ap.add_argument("--out", type=Path, default=Path("data/latency"))
    args = ap.parse_args()

    load_dotenv()
    if not (
        os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")
    ):
        sys.exit("Telegram is not configured: fill in .env (see .env.example)")
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / f"{datetime.now():%Y%m%d-%H%M%S}.log"
    cmd = [str(ROOT / ".venv/bin/cambox"), "run", "--site", args.site]
    print(f"{' '.join(cmd)} for {args.minutes:g} min, log -> {log_path}")
    child = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT
    )
    samples: list[tuple[float, float, float, float]] = []
    deadline = time.monotonic() + args.minutes * 60
    signal.signal(signal.SIGINT, lambda *_: child.send_signal(signal.SIGINT))
    signal.signal(signal.SIGALRM, lambda *_: child.send_signal(signal.SIGINT))
    signal.setitimer(signal.ITIMER_REAL, max(1.0, deadline - time.monotonic()))
    with open(log_path, "w") as fh:
        assert child.stdout is not None
        for line in child.stdout:
            fh.write(line)
            m = LINE.search(line)
            if m:
                total, clip, queue, upload = (float(x) for x in m.groups()[1:])
                samples.append((total, clip, queue, upload))
                print(
                    f"#{len(samples)} {m[1]}: {total:.1f} s "
                    f"(clip {clip:.1f}, queue {queue:.1f}, upload {upload:.1f})"
                )
    child.wait()
    if not samples:
        print("no deliveries measured; is the stand up and Telegram reachable?")
        return 1
    totals = [s[0] for s in samples]
    cols = list(zip(*samples))
    print(
        f"\n{len(samples)} alerts delivered in {args.minutes:g} min: "
        f"median {statistics.median(totals):.1f} s, p95 {p95(totals):.1f} s, "
        f"max {max(totals):.1f} s"
    )
    print(
        f"  median clip (post-roll + encoding) {statistics.median(cols[1]):.1f} s, "
        f"queue {statistics.median(cols[2]):.1f} s, upload {statistics.median(cols[3]):.1f} s"
    )
    print(
        "| alerts | median | p95 | max | clip | queue | upload |\n|---|---|---|---|---|---|---|\n"
        f"| {len(samples)} | {statistics.median(totals):.1f} s | {p95(totals):.1f} s | "
        f"{max(totals):.1f} s | {statistics.median(cols[1]):.1f} s | "
        f"{statistics.median(cols[2]):.1f} s | {statistics.median(cols[3]):.1f} s |"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
