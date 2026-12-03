import json
import tracemalloc

from cambox.memprof import MemLog, glibc_malloc, kernel_memory


def test_kernel_memory_splits_anonymous_pages():
    k = kernel_memory()
    assert k["rssanon"] > 0 and k["threads"] >= 1
    # Heap plus unnamed anonymous mappings cover most of the anonymous RSS
    # (the rest is anonymous pages of named mappings, stacks and the like).
    assert k["heap_mib"] + k["anon_maps_mib"] <= k["rssanon"] + 1
    assert k["anon_maps"] >= 1


def test_glibc_malloc_reports_use_and_free():
    m = glibc_malloc()
    if m is None:
        return  # not glibc
    assert m["in_use_mib"] > 0
    assert m["arenas_mib"] + m["mmap_mib"] >= m["in_use_mib"] * 0.5


def test_memlog_records_growth_and_app_state(tmp_path):
    held = []
    log = MemLog(tmp_path / "m.jsonl", every=3600, extra=lambda: {"n": len(held)})
    tracemalloc.start(5)
    try:
        first = log.record("start")
        held.extend(bytearray(1024) for _ in range(2000))  # about 2 MiB
        second = log.record("timer")
    finally:
        tracemalloc.stop()
    assert first["app"] == {"n": 0} and second["app"] == {"n": 2000}
    assert second["python"]["traced_mib"] - first["python"]["traced_mib"] >= 1.5
    grew = second["python"]["grew"]
    assert grew and "test_memprof.py" in grew[0]["where"]
    lines = (tmp_path / "m.jsonl").read_text().splitlines()
    assert [json.loads(line)["why"] for line in lines] == ["start", "timer"]


def test_memlog_survives_a_failing_extra(tmp_path):
    def boom():
        raise RuntimeError("no")

    log = MemLog(tmp_path / "m.jsonl", extra=boom)
    tracemalloc.start(1)
    try:
        rec = log.record()
    finally:
        tracemalloc.stop()
    assert rec["app"] == {"error": "RuntimeError('no')"}
