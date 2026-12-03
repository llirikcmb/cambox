#!/usr/bin/env python3
"""Soak test harness (brief, section 8: 12 h on four streams, no growth in
memory, no restarts).

    uv run tools/soak.py --hours 12                # the real thing, overnight
    uv run tools/soak.py --hours 0.05 -- --camera yard   # 3 min dry run, args after -- go to cambox

Runs `cambox run` as a child process and, once a minute, appends a row to
data/soak/<start>.csv: wall time, uptime, RSS, anonymous memory (resident)
and the part of it the kernel has swapped out, CPU of the last minute,
threads, open file descriptors, GPU memory of the process, GPU utilisation,
disk used by clips. RSS alone is not a leak metric: the kernel drops a
process's clean library pages and swaps its idle heap when something else
needs the RAM, so RSS can fall by a gigabyte overnight while the heap stays
the same. Anonymous memory plus swap is what the process really holds and
only grows if the process keeps more. If the child exits before the deadline the exit is
logged to the same directory and the child is started again, so the test
keeps collecting data and the report shows the restart. Before starting it
checks that the stand is up: MediaMTX answers on the RTSP port, the
TensorRT engines exist when `detector.tensorrt` is on.

`tools/soak_report.py` turns the CSV and the SQLite history into a summary
and a chart.

The CSV says whether memory grows; to see what grows, run with `--mem-log`
and the child is started with `cambox run --mem-log data/soak/<start>.mem.jsonl`,
which records every 30 min (and on `kill -USR1 <pid>`) the kernel's view of
the memory, glibc malloc's view and Python's (tracemalloc), see
`cambox/memprof.py`; `tools/mem_report.py` prints the comparison. Each
record stalls the cameras for a few seconds (tracemalloc walks the heap
under the GIL), which shows as a dip in the fps chart, so it is off by
default and meant for a run that investigates a growth the CSV has shown.
`MALLOC_*` variables in the environment (for example
`MALLOC_ARENA_MAX=2 make soak`) reach cambox and are noted in the records,
so allocator experiments stay attributable.
"""

from __future__ import annotations

import argparse
import csv
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cambox import config

CLK_TCK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def proc_stats(pid: int) -> tuple[float, int, int, int, int, int]:
    """(cpu seconds so far, rss MiB, anonymous MiB, swapped MiB, threads,
    open fds) of a process."""
    with open(f"/proc/{pid}/stat") as fh:
        fields = fh.read().rsplit(")", 1)[1].split()
    cpu = (int(fields[11]) + int(fields[12])) / CLK_TCK  # utime + stime
    threads = int(fields[17])
    with open(f"/proc/{pid}/statm") as fh:
        rss = int(fh.read().split()[1]) * PAGE // 2**20
    mem = {}
    with open(f"/proc/{pid}/status") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("RssAnon", "VmSwap"):
                mem[key] = int(rest.split()[0]) // 1024  # kB -> MiB
    fds = len(os.listdir(f"/proc/{pid}/fd"))
    return cpu, rss, mem.get("RssAnon", 0), mem.get("VmSwap", 0), threads, fds


def gpu_stats(pid: int) -> tuple[int, int]:
    """(MiB held by the process, GPU utilisation %)."""
    mem = 0
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    for line in out.splitlines():
        p, m = (x.strip() for x in line.split(","))
        if p.isdigit() and int(p) == pid:
            mem = int(m)
    util = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return mem, int(util.splitlines()[0]) if util else 0


def dir_mib(path: Path) -> int:
    return (
        sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) // 2**20
        if path.exists()
        else 0
    )


def preflight(site: config.SiteConfig) -> None:
    host, port = "localhost", 8554
    for cam in site.cameras:
        url = cam.rtsp_url
        if url.startswith("rtsp://"):
            hp = url[7:].split("/", 1)[0]
            host, port = (hp.split(":") + ["554"])[:2] if ":" in hp else (hp, "554")
            port = int(port)
            break
    try:
        socket.create_connection((host, port), timeout=3).close()
    except OSError as e:
        sys.exit(
            f"RTSP server {host}:{port} not reachable ({e}); start the stand with `make streams`"
        )
    if site.detector.tensorrt:
        from cambox.detect.yolo import engine_path, input_shape

        missing = [
            engine_path(
                site.detector.model,
                input_shape(c.imgsz or site.detector.imgsz, (1080, 1920)),
            )
            for c in site.cameras
        ]
        missing = sorted({str(p) for p in missing if not p.exists()})
        if missing:
            sys.exit(f"missing engines {missing}; run `cambox export`")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--site", default="configs/site.json")
    ap.add_argument("--every", type=float, default=60.0, help="sampling interval, s")
    ap.add_argument("--out", type=Path, default=Path("data/soak"))
    ap.add_argument(
        "--mem-every",
        type=float,
        default=1800.0,
        help="interval of the memory breakdown records, s (default: %(default)s)",
    )
    ap.add_argument(
        "--mem-log",
        action="store_true",
        help="also record the memory breakdown (cambox run --mem-log); "
        "each record stalls the cameras for a few seconds",
    )
    ap.add_argument(
        "cambox_args", nargs="*", help="extra arguments for `cambox run` (after --)"
    )
    args = ap.parse_args()

    site = config.load(args.site)
    preflight(site)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = args.out / f"{stamp}.csv"
    log_path = args.out / f"{stamp}.log"
    events_path = args.out / f"{stamp}.events"
    mem_path = args.out / f"{stamp}.mem.jsonl"
    deadline = time.monotonic() + args.hours * 3600
    cmd = [str(ROOT / ".venv/bin/cambox"), "run", "--site", args.site]
    if args.mem_log:
        cmd += ["--mem-log", str(mem_path), "--mem-every", str(args.mem_every)]
    cmd += args.cambox_args
    malloc_env = {k: v for k, v in os.environ.items() if k.startswith("MALLOC_")}
    print(
        f"soak for {args.hours:g} h: {' '.join(cmd)}\n  samples -> {csv_path}\n  log     -> {log_path}"
        + (f"\n  memory  -> {mem_path}" if args.mem_log else "")
        + (f"\n  env       {malloc_env}" if malloc_env else "")
    )

    stop = False

    def on_signal(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)

    restarts = 0
    with open(csv_path, "w", newline="") as fh, open(log_path, "ab") as logfh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "time",
                "uptime_s",
                "rss_mib",
                "anon_mib",
                "swap_mib",
                "cpu_pct",
                "threads",
                "fds",
                "gpu_mib",
                "gpu_util",
                "clips_mib",
                "run",
            ]
        )
        fh.flush()
        while not stop and time.monotonic() < deadline:
            started = time.monotonic()
            child = subprocess.Popen(
                cmd, stdout=logfh, stderr=subprocess.STDOUT, cwd=ROOT
            )
            last_cpu, last_t = 0.0, started
            next_sample = started + args.every
            while not stop and time.monotonic() < deadline and child.poll() is None:
                time.sleep(min(1.0, max(0.0, next_sample - time.monotonic())))
                if time.monotonic() < next_sample:
                    continue
                next_sample += args.every
                try:
                    cpu, rss, anon, swap, threads, fds = proc_stats(child.pid)
                except (FileNotFoundError, ProcessLookupError):
                    break
                now = time.monotonic()
                cpu_pct = 100 * (cpu - last_cpu) / (now - last_t)
                last_cpu, last_t = cpu, now
                gpu_mib, gpu_util = gpu_stats(child.pid)
                writer.writerow(
                    [
                        datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                        int(now - started),
                        rss,
                        anon,
                        swap,
                        f"{cpu_pct:.0f}",
                        threads,
                        fds,
                        gpu_mib,
                        gpu_util,
                        dir_mib(Path(site.clips.dir)),
                        restarts + 1,
                    ]
                )
                fh.flush()
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                break
            # The child died on its own: note it and start again.
            restarts += 1
            with open(events_path, "a") as ev:
                ev.write(
                    f"{datetime.now():%Y-%m-%dT%H:%M:%S} cambox exited with code {child.returncode} "
                    f"after {time.monotonic() - started:.0f} s, restart #{restarts}\n"
                )
            print(
                f"cambox exited with code {child.returncode}, restarting (#{restarts})",
                file=sys.stderr,
            )
            time.sleep(5)
    print(
        f"done: {restarts} unplanned restart(s); report with: uv run tools/soak_report.py {csv_path}"
    )
    return 1 if restarts else 0


if __name__ == "__main__":
    sys.exit(main())
