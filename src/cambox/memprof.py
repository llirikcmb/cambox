"""Where the process memory goes, for the soak test.

The per-minute soak CSV says *whether* anonymous memory grows; this module
says *what* grows. `MemLog` appends one JSON record to a file every
`every` seconds and on SIGUSR1 (`kill -USR1 <pid>` for a snapshot on
demand), each with three views of the same process:

* kernel: RSS, anonymous memory and swap from /proc/self/status, and the
  anonymous part split by mapping from /proc/self/smaps: the main heap
  (`[heap]`, what glibc's main arena got from brk), the unnamed anonymous
  mappings (glibc's per-thread arenas, 64 MiB each on x86-64, plus big
  blocks that malloc took with mmap and CUDA's pinned buffers) and how many
  of them there are;
* glibc malloc (`mallinfo2`): bytes the arenas hold from the kernel, bytes
  the program actually has in use and bytes sitting free inside the arenas.
  Growth of "in use" is a real leak somewhere in C or Python; growth of
  "free" with flat "in use" is fragmentation or arena growth, which
  `MALLOC_ARENA_MAX` and `MALLOC_TRIM_THRESHOLD_` tame;
* Python (`tracemalloc`): bytes held by Python objects, the top source
  lines by size and the lines that grew most since the previous record.
  If this total is flat while "in use" grows, the growth is in native
  code (OpenCV, FFmpeg, TensorRT, the CUDA driver).

tracemalloc costs a few percent of CPU and keeps a trace per live
allocation; its own memory is reported separately (`tracemalloc_mib`) so
it can be subtracted. It is on only when `cambox run --mem-log` is used.
`tools/mem_report.py` turns the file into a table.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import signal
import threading
import time
import tracemalloc
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

MIB = 2**20


class _Mallinfo2(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            "arena",
            "ordblks",
            "smblks",
            "hblks",
            "hblkhd",
            "usmblks",
            "fsmblks",
            "uordblks",
            "fordblks",
            "keepcost",
        )
    ]


def glibc_malloc() -> dict[str, float] | None:
    """glibc allocator totals over all arenas, MiB; None without glibc."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallinfo2.restype = _Mallinfo2
        mi = libc.mallinfo2()
    except (OSError, AttributeError):
        return None
    return {
        "arenas_mib": round(mi.arena / MIB, 1),  # from brk/mmap for arenas
        "mmap_mib": round(mi.hblkhd / MIB, 1),  # big blocks mmapped directly
        "in_use_mib": round((mi.uordblks + mi.hblkhd) / MIB, 1),
        "free_mib": round(mi.fordblks / MIB, 1),  # free inside the arenas
        "trimmable_mib": round(mi.keepcost / MIB, 1),  # top chunk, returnable
    }


def kernel_memory(pid: int | str = "self") -> dict[str, float | int]:
    """RSS/anon/swap from /proc/<pid>/status and the anonymous memory split
    by mapping from /proc/<pid>/smaps, MiB."""
    out: dict[str, float | int] = {}
    with open(f"/proc/{pid}/status") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("VmRSS", "RssAnon", "RssFile", "VmSwap", "Threads"):
                value = int(rest.split()[0])
                out[key.lower()] = value if key == "Threads" else round(value / 1024, 1)
    heap = anon = anon_n = big = 0
    name = ""
    with open(f"/proc/{pid}/smaps") as fh:
        for line in fh:
            if line[0] in "0123456789abcdef" and "-" in line.split()[0]:
                parts = line.split()
                name = parts[5] if len(parts) > 5 else ""
            elif line.startswith("Anonymous:"):
                kib = int(line.split()[1])
                if name == "[heap]":
                    heap += kib
                elif name == "" and kib:
                    anon += kib
                    anon_n += 1
                    big = max(big, kib)
    out["heap_mib"] = round(heap / 1024, 1)
    out["anon_maps_mib"] = round(anon / 1024, 1)
    out["anon_maps"] = anon_n
    out["largest_anon_map_mib"] = round(big / 1024, 1)
    return out


def _top(stats, n: int, key: str) -> list[dict]:
    rows = []
    for st in stats[:n]:
        frame = st.traceback[0]
        rows.append(
            {
                "where": f"{frame.filename}:{frame.lineno}",
                "kib": round(getattr(st, key) / 1024, 1),
                "count": st.count,
            }
        )
    return rows


def _short(path: str) -> str:
    for marker in ("/site-packages/", "/src/"):
        i = path.find(marker)
        if i >= 0:
            return path[i + len(marker) :]
    return path


class MemLog:
    """Periodic memory records to a JSON-lines file; see the module doc."""

    def __init__(
        self,
        path: Path,
        every: float = 3600.0,
        extra: Callable[[], dict] | None = None,
        top: int = 15,
        frames: int = 5,
    ) -> None:
        self.path = Path(path)
        self.every = every
        self.extra = extra
        self.top = top
        self.frames = frames
        self._started = time.monotonic()
        self._prev: tracemalloc.Snapshot | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="memlog", daemon=True)
        self._lock = threading.Lock()

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tracemalloc.start(self.frames)
        try:
            signal.signal(signal.SIGUSR1, lambda *_: self._wake.set())
        except ValueError:
            pass  # not the main thread (tests); periodic records still work
        self._thread.start()
        log.info(
            "memory log -> %s every %.0f s (SIGUSR1 for one now); tracemalloc on",
            self.path,
            self.every,
        )

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=30)
        self.record("stop")
        tracemalloc.stop()

    def _loop(self) -> None:
        self.record("start")
        while not self._stop.is_set():
            self._wake.wait(self.every)
            if self._stop.is_set():
                break
            self.record("signal" if self._wake.is_set() else "timer")
            self._wake.clear()

    def record(self, why: str = "timer") -> dict:
        """Take one record, append it to the file and return it."""
        with self._lock:
            rec = self.snapshot()
            rec["why"] = why
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        log.info(
            "memory: anon %.0f MiB, malloc in use %s MiB, python %.0f MiB (%s)",
            rec["kernel"].get("rssanon", 0),
            (rec.get("malloc") or {}).get("in_use_mib", "?"),
            rec["python"]["traced_mib"],
            why,
        )
        return rec

    def snapshot(self) -> dict:
        now = time.monotonic()
        snap = tracemalloc.take_snapshot().filter_traces(
            (
                tracemalloc.Filter(False, tracemalloc.__file__),
                tracemalloc.Filter(False, "<frozen *"),
                tracemalloc.Filter(False, "*/linecache.py"),
            )
        )
        traced, peak = tracemalloc.get_traced_memory()
        python = {
            "traced_mib": round(traced / MIB, 1),
            "peak_mib": round(peak / MIB, 1),
            "tracemalloc_mib": round(tracemalloc.get_tracemalloc_memory() / MIB, 1),
            "gc_objects": len(gc.get_objects()),
            "gc_counts": list(gc.get_count()),
            "top": _top(snap.statistics("lineno"), self.top, "size"),
        }
        if self._prev is not None:
            diff = snap.compare_to(self._prev, "lineno")
            python["grew"] = _top(diff, self.top, "size_diff")
        for row in python["top"] + python.get("grew", []):
            row["where"] = _short(row["where"])
        self._prev = snap
        rec = {
            "time": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "uptime_s": int(now - self._started),
            "kernel": kernel_memory(),
            "malloc": glibc_malloc(),
            "python": python,
            "env": {k: os.environ[k] for k in os.environ if k.startswith("MALLOC_")},
        }
        if self.extra is not None:
            try:
                rec["app"] = self.extra()
            except Exception as e:  # noqa: BLE001  diagnostics must not kill the box
                rec["app"] = {"error": repr(e)}
        return rec
