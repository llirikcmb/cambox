#!/usr/bin/env python3
"""Read the memory breakdown of a soak run and say where the growth is.

    uv run tools/mem_report.py data/soak/20261202-210000.mem.jsonl

Input: the JSON-lines file written by `cambox run --mem-log` (one record per
half hour by default, see `cambox/memprof.py`). Prints one line per record
with the kernel's, glibc malloc's and Python's view of the memory, then the
change from the first record after the warm-up hour to the last one, split
into: Python objects (tracemalloc), native memory in use (malloc in use
minus Python), free memory kept inside the allocator (fragmentation or
arenas), and anonymous memory the allocator does not know about (CUDA
pinned buffers and other mmaps). The Python source lines that grew most
between those two records come last.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def app_total(rec: dict) -> str:
    app = rec.get("app") or {}
    tracks = lost = removed = 0
    for cam in app.values():
        if isinstance(cam, dict):
            tracks += cam.get("tracks", 0)
            tr = cam.get("tracker") or {}
            lost += tr.get("lost_stracks", 0)
            removed += tr.get("removed_stracks", 0)
    return f"{tracks}/{lost}/{removed}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mem_jsonl", type=Path)
    ap.add_argument("--after", type=float, default=1.0, help="skip the first N h")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    rows = load(args.mem_jsonl)
    if len(rows) < 2:
        sys.exit("need at least two records")
    env = rows[0].get("env") or {}
    print(f"{len(rows)} records, {rows[0]['time']} to {rows[-1]['time']}")
    if env:
        print("allocator env:", " ".join(f"{k}={v}" for k, v in env.items()))
    print(
        f"{'time':<9}{'up h':>6}{'anon':>7}{'heap':>7}{'anon maps':>12}"
        f"{'malloc held':>12}{'in use':>8}{'free':>7}{'python':>8}{'tm':>5}"
        f"{'objects':>9}  tracks/lost/removed"
    )
    for r in rows:
        k, m, p = r["kernel"], r.get("malloc") or {}, r["python"]
        print(
            f"{r['time'][11:]:<9}{r['uptime_s'] / 3600:>6.1f}{k.get('rssanon', 0):>7.0f}"
            f"{k.get('heap_mib', 0):>7.0f}"
            f"{k.get('anon_maps', 0):>5}x{k.get('anon_maps_mib', 0):>6.0f}"
            f"{m.get('arenas_mib', 0) + m.get('mmap_mib', 0):>12.0f}"
            f"{m.get('in_use_mib', 0):>8.0f}{m.get('free_mib', 0):>7.0f}"
            f"{p.get('traced_mib', 0):>8.0f}{p.get('tracemalloc_mib', 0):>5.0f}"
            f"{p.get('gc_objects', 0):>9}  {app_total(r)}"
        )

    first = next((r for r in rows if r["uptime_s"] >= args.after * 3600), rows[1])
    last = rows[-1]
    if first is last:
        first = rows[0]
    hours = (last["uptime_s"] - first["uptime_s"]) / 3600
    if hours <= 0:
        sys.exit("records too close together to compare")

    def d(section: str, key: str) -> float:
        return (last[section] or {}).get(key, 0) - (first[section] or {}).get(key, 0)

    anon = d("kernel", "rssanon") + d("kernel", "vmswap")
    python = d("python", "traced_mib")
    tm = d("python", "tracemalloc_mib")
    in_use = d("malloc", "in_use_mib")
    free = d("malloc", "free_mib")
    held = d("malloc", "arenas_mib") + d("malloc", "mmap_mib")
    outside = anon - held
    native = in_use - python - tm
    print(
        f"\nchange from {first['time'][11:16]} to {last['time'][11:16]} ({hours:.1f} h), MiB:"
    )
    print(f"  anonymous memory + swap        {anon:+8.0f}  ({anon / hours:+.1f}/h)")
    print(f"    Python objects (tracemalloc) {python:+8.0f}")
    print(f"    tracemalloc's own traces     {tm:+8.0f}  (profiling overhead)")
    print(f"    native, in use via malloc    {native:+8.0f}  (C/C++ libraries)")
    print(f"    free inside malloc arenas    {free:+8.0f}  (fragmentation, arenas)")
    print(f"    outside malloc (mmap, CUDA)  {outside:+8.0f}")
    print(
        f"  Python objects: {first['python'].get('gc_objects', 0)} -> "
        f"{last['python'].get('gc_objects', 0)}; tracker state {app_total(first)} -> "
        f"{app_total(last)}"
    )

    before = {t["where"]: t["kib"] for t in first["python"].get("top", [])}
    grown = sorted(
        (
            (t["kib"] - before.get(t["where"], 0.0), t["kib"], t["count"], t["where"])
            for t in last["python"].get("top", [])
        ),
        reverse=True,
    )
    print(
        f"\nPython lines that grew most (of the top {len(grown)} by size at the end):"
    )
    for delta, kib, count, where in grown[: args.top]:
        print(f"  {delta:+9.0f} KiB  now {kib:9.0f} KiB in {count:7d} blocks  {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
