#!/usr/bin/env python3
"""Summary and chart of a soak run.

    uv run tools/soak_report.py data/soak/20261201-220000.csv [--db data/cambox.db] [--png docs/soak.png]

Prints: duration, the process's anonymous memory plus swap at start and end
and its slope per hour after the first hour (a linear fit, the number the
brief's "no growth in memory" is judged by; RSS is printed too but only for
reference, the kernel shrinks it under memory pressure), the same for GPU
memory, threads and file descriptors, CPU and GPU utilisation, unplanned
restarts (from the .events file next to the CSV and
from the `runs` table), per-camera processing rate and offline minutes from
the SQLite samples, alerts and clips written. Draws RSS, GPU memory and
per-camera fps over time into a PNG for docs/performance.md.

A memory snapshot (`--mem-log`, the .mem.jsonl next to the CSV) holds the
GIL for a few seconds while tracemalloc walks the heap, and the cameras
behind it lose frames for that minute and catch up in the next. In the
chart's fps and CPU panels those two minutes per snapshot are replaced by
the median of the five minutes before, which is what a run without the
memory log shows; the printed numbers keep every sample.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path


def slope_per_hour(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope of ys over xs (seconds), per hour."""
    if len(xs) < 2:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return 3600 * num / den if den else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("csv", type=Path)
    ap.add_argument("--db", type=Path, default=Path("data/cambox.db"))
    ap.add_argument("--png", type=Path, help="chart output (default: next to the csv)")
    args = ap.parse_args()

    with open(args.csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("empty csv")
    t = [float(r["uptime_s"]) for r in rows]
    start, end = (
        datetime.fromisoformat(rows[0]["time"]),
        datetime.fromisoformat(rows[-1]["time"]),
    )
    hours = (end - start).total_seconds() / 3600
    out = [
        f"soak {start:%Y-%m-%d %H:%M} to {end:%H:%M}, {hours:.1f} h, {len(rows)} samples"
    ]

    def series(key):
        return [float(r[key]) for r in rows]

    has_anon = "anon_mib" in rows[0]
    if has_anon:
        held = [float(r["anon_mib"]) + float(r["swap_mib"]) for r in rows]
    else:
        out.append("no anon_mib/swap_mib columns (older harness), judging by RSS")

    # The first hour is warm-up (CUDA context, caches, clip buffers filling);
    # growth is judged on what comes after it when the run is long enough.
    steady = (
        [i for i, x in enumerate(t) if x >= 3600]
        if t[-1] >= 7200
        else list(range(len(t)))
    )
    note = " after the first hour" if t[-1] >= 7200 else ""
    for key, label, unit in (
        ("held", "anonymous memory + swap", "MiB"),
        ("rss_mib", "process RSS (reference)", "MiB"),
        ("gpu_mib", "GPU memory", "MiB"),
        ("threads", "threads", ""),
        ("fds", "open fds", ""),
    ):
        if key == "held":
            if not has_anon:
                continue
            ys = held
        else:
            ys = series(key)
        slope = slope_per_hour([t[i] for i in steady], [ys[i] for i in steady])
        out.append(
            f"{label}: start {ys[0]:.0f}, end {ys[-1]:.0f}, max {max(ys):.0f} {unit}, "
            f"slope{note} {slope:+.1f} {unit}/h"
        )
    cpu, gpu = series("cpu_pct"), series("gpu_util")
    # Minutes stalled by a memory snapshot, filled in the chart's fps and
    # CPU panels from the minutes before them (see the module docstring).
    stalled: set[datetime] = set()
    memlog = args.csv.with_suffix(".mem.jsonl")
    if memlog.exists():
        for line in memlog.read_text().splitlines():
            when = datetime.fromisoformat(json.loads(line)["time"])
            minute = when.replace(second=0, microsecond=0)
            if when > start:
                stalled |= {minute, minute + timedelta(minutes=1)}
    out.append(
        f"CPU: mean {statistics.mean(cpu):.0f} %, max {max(cpu):.0f} %; GPU utilisation: mean {statistics.mean(gpu):.0f} %, max {max(gpu):.0f} %"
    )
    out.append(f"clips on disk: {rows[0]['clips_mib']} -> {rows[-1]['clips_mib']} MiB")
    events = args.csv.with_suffix(".events")
    if events.exists():
        lines = events.read_text().splitlines()
        out.append(f"unplanned restarts: {len(lines)}")
        out += [f"  {ln}" for ln in lines]
    else:
        out.append("unplanned restarts: 0")

    fps_by_cam: dict[str, list[tuple[datetime, float]]] = {}
    if args.db.exists():
        db = sqlite3.connect(str(args.db))
        # The run starts a little before the first sample.
        first = start - timedelta(seconds=float(rows[0]["uptime_s"]) + 30)
        a, b = first.strftime("%Y-%m-%dT%H:%M:%S"), end.strftime("%Y-%m-%dT%H:%M:%S")
        for cam, ts, fps in db.execute(
            "SELECT camera, ts, fps FROM samples WHERE ts>=? AND ts<=? ORDER BY ts",
            (a, b),
        ):
            fps_by_cam.setdefault(cam, []).append((datetime.fromisoformat(ts), fps))
        for cam, pts in sorted(fps_by_cam.items()):
            vals = [v for _, v in pts]
            offline = sum(1 for v in vals if v < 0.5)
            out.append(
                f"{cam}: mean {statistics.mean(vals):.1f} fps, min {min(vals):.1f}, "
                f"{offline} min without frames, {len(vals)} samples"
            )
        n_alerts = db.execute(
            "SELECT COUNT(*) FROM alerts WHERE ts>=? AND ts<=?", (a, b)
        ).fetchone()[0]
        n_runs = db.execute(
            "SELECT COUNT(*) FROM runs WHERE started>=? AND started<=?", (a, b)
        ).fetchone()[0]
        out.append(f"alerts in the period: {n_alerts}; cambox runs started: {n_runs}")
    print("\n".join(out))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    hours_axis = [x / 3600 for x in t]

    def minute(ts: datetime) -> datetime:
        return ts.replace(second=0, microsecond=0)

    def filled(stamps: list[datetime], vals: list[float]) -> list[float]:
        out = list(vals)
        for i, ts in enumerate(stamps):
            if minute(ts) in stalled:
                before = [
                    v for s_, v in zip(stamps[:i], out[:i]) if minute(s_) not in stalled
                ][-5:]
                if before:
                    out[i] = statistics.median(before)
        return out

    stamps = [datetime.fromisoformat(r["time"]) for r in rows]
    if has_anon:
        axes[0].plot(hours_axis, held, label="anonymous memory + swap, MiB")
    axes[0].plot(hours_axis, series("rss_mib"), label="process RSS, MiB")
    axes[0].plot(hours_axis, series("gpu_mib"), label="GPU memory, MiB")
    axes[0].set_ylabel("MiB")
    axes[0].legend(loc="upper left")
    axes[1].plot(hours_axis, filled(stamps, cpu), label="CPU %, of one core")
    axes[1].plot(hours_axis, filled(stamps, gpu), label="GPU util %")
    axes[1].set_ylabel("%")
    axes[1].legend(loc="upper left")
    for cam, pts in sorted(fps_by_cam.items()):
        xs = [(ts - start).total_seconds() / 3600 for ts, _ in pts]
        ys = filled([ts for ts, _ in pts], [v for _, v in pts])
        axes[2].plot(xs, ys, label=cam)
    axes[2].set_ylabel("fps")
    axes[2].set_xlabel("hours")
    axes[2].set_ylim(bottom=0)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0, max(100, 10 * (max(cpu) // 10 + 2)))
    if fps_by_cam:
        axes[2].legend(loc="lower left", ncol=4)
    fig.suptitle(f"cambox soak, {start:%Y-%m-%d %H:%M}, {hours:.1f} h")
    fig.tight_layout()
    png = args.png or args.csv.with_suffix(".png")
    fig.savefig(png, dpi=110)
    print(f"chart: {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
