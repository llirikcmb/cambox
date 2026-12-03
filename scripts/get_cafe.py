#!/usr/bin/env python3
"""Fetch the counter camera's footage from the Café dataset's own archive.

    python3 scripts/get_cafe.py [data/samples]

Café (POSTECH, Kim et al., ECCV 2024, https://dk-kim.github.io/CAFE) is
published as one 133 GB zip of JPEG frames on Google Drive, about 5 frames
per second of video. Camera `counter` is 43:30 to 51:20 of video 6 (the
camera above the cash desk of café B), which is 2350 frames, 1.1 GB of
JPEG. The archive is never downloaded whole: the server answers HTTP range
requests, so this reads the zip's central directory (52 MB), takes the
entries of those frames and fetches each frame by its offset, 16 at a
time, then joins them with ffmpeg into `<dest>/cafe_vid6_4330-5120.mp4`
(1080p, 5 fps, 470 s, about 540 MB). Frames already fetched are kept
between runs, so an interrupted download resumes; the frames are deleted
once the video exists. Needs `curl` and `ffmpeg`.

The licence terms of the dataset are being clarified with its authors;
this repository redistributes nothing of it (docs/requirements.md).
"""

from __future__ import annotations

import concurrent.futures as cf
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

FILE_ID = "1_JhgdZ6K3ib8xagu6QSL_NKbjIkd-lU6"
URL = f"https://drive.usercontent.google.com/download?id={FILE_ID}&export=download&confirm=t"
VIDEO = 6
FIRST = 43 * 60 * 5 + 30 * 5  # 43:30 at 5 fps, counted over the video's frames in order
COUNT = 470 * 5
OUT_NAME = "cafe_vid6_4330-5120.mp4"
WORKERS = 16


def get(first: int, last: int) -> bytes:
    """Bytes first..last (inclusive) of the archive."""
    r = subprocess.run(
        [
            "curl",
            "-sSfL",
            "-m",
            "600",
            "-A",
            "Mozilla/5.0",
            "-r",
            f"{first}-{last}",
            URL,
        ],
        capture_output=True,
        check=True,
    )
    return r.stdout


def archive_size() -> int:
    r = subprocess.run(
        [
            "curl",
            "-sSfL",
            "-m",
            "60",
            "-A",
            "Mozilla/5.0",
            "-r",
            "0-0",
            "-D",
            "-",
            "-o",
            "/dev/null",
            URL,
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    m = re.search(r"(?i)content-range: bytes 0-0/(\d+)", r.stdout)
    if not m:
        sys.exit(
            "the server did not answer the range request; is the Drive link still valid?"
        )
    return int(m.group(1))


def central_directory(size: int) -> bytes:
    """The zip64 central directory of the archive."""
    tail = get(size - 65536, size - 1)
    i = tail.rfind(b"PK\x06\x07")  # zip64 end of central directory locator
    if i < 0:
        sys.exit("no zip64 locator at the end of the archive")
    (eocd64_at,) = struct.unpack_from("<Q", tail, i + 8)
    rec = get(eocd64_at, eocd64_at + 55)
    if rec[:4] != b"PK\x06\x06":
        sys.exit("bad zip64 end of central directory record")
    cd_size, cd_at = struct.unpack_from("<QQ", rec, 40)
    print(f"central directory: {cd_size / 2**20:.0f} MB", flush=True)
    return get(cd_at, cd_at + cd_size - 1)


Entry = tuple[
    int, int, int, int, int, int, str
]  # clip, frame, method, csize, usize, offset, name


def frames_of_video(cd: bytes, video: int) -> list[Entry]:
    """Every frame of the video in the archive, in order."""
    want = re.compile(
        rf"Cafe_Dataset/Dataset/cafe/{video}/(\d+)/images/frames_(\d+)\.jpg$"
    )
    out = []
    pos = 0
    while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        method, csize, usize = (
            struct.unpack_from("<H", cd, pos + 10)[0],
            *struct.unpack_from("<LL", cd, pos + 20),
        )
        n, e, c = struct.unpack_from("<HHH", cd, pos + 28)
        (lho,) = struct.unpack_from("<L", cd, pos + 42)
        name = cd[pos + 46 : pos + 46 + n].decode("utf-8", "replace")
        extra = cd[pos + 46 + n : pos + 46 + n + e]
        # zip64 extra: the 64-bit values of the fields that overflowed, in this order.
        j = 0
        while j + 4 <= len(extra):
            tag, ln = struct.unpack_from("<HH", extra, j)
            if tag == 1:
                vals = list(struct.unpack_from(f"<{ln // 8}Q", extra, j + 4))
                if usize == 0xFFFFFFFF:
                    usize = vals.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = vals.pop(0)
                if lho == 0xFFFFFFFF:
                    lho = vals.pop(0)
                break
            j += 4 + ln
        m = want.match(name)
        if m:
            out.append((int(m[1]), int(m[2]), method, csize, usize, lho, name))
        pos += 46 + n + e + c
    return sorted(out)


def fetch_frame(entry: Entry, dest: Path) -> None:
    _clip, _frame, method, csize, usize, lho, name = entry
    if dest.exists() and dest.stat().st_size == usize:
        return
    err: Exception | None = None
    for _ in range(4):
        try:
            raw = get(lho, lho + 30 + len(name) + 1024 + csize)
            if raw[:4] != b"PK\x03\x04":
                raise ValueError("no local header")
            n, e = struct.unpack_from("<HH", raw, 26)
            data = raw[30 + n + e : 30 + n + e + csize]
            if method == 8:
                data = zlib.decompress(data, -15)
            elif method != 0:
                raise ValueError(f"compression method {method}")
            if len(data) != usize or data[:2] != b"\xff\xd8":
                raise ValueError("not a complete jpeg")
            dest.write_bytes(data)
            return
        except (subprocess.CalledProcessError, ValueError, zlib.error) as exc:
            err = exc
    raise RuntimeError(f"{name}: {err}")


def main() -> int:
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "data/samples")
    out = dest / OUT_NAME
    if out.exists() and out.stat().st_size > 0:
        print(f"skip  {out}")
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    frames_dir = dest / "cafe_frames"
    frames_dir.mkdir(exist_ok=True)

    print(
        "get   Café video 6, 43:30 to 51:20 (1.1 GB of frames from the dataset's archive)",
        flush=True,
    )
    cd = central_directory(archive_size())
    frames = frames_of_video(cd, VIDEO)
    del cd
    if len(frames) < FIRST + COUNT:
        sys.exit(
            f"video {VIDEO} has {len(frames)} frames in the archive, expected at least {FIRST + COUNT}"
        )
    wanted = frames[FIRST : FIRST + COUNT]
    jobs = [(entry, frames_dir / f"{i:05d}.jpg") for i, entry in enumerate(wanted)]
    done = 0
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for _ in ex.map(lambda j: fetch_frame(*j), jobs):
            done += 1
            if done % 250 == 0 or done == len(jobs):
                print(f"      {done}/{len(jobs)} frames", flush=True)

    lst = frames_dir / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\nduration 0.2\n" for _, p in jobs))
    tmp = out.with_suffix(".part.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-vf",
            "fps=5,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            str(tmp),
        ],
        check=True,
    )
    tmp.rename(out)
    for _, p in jobs:
        p.unlink()
    lst.unlink()
    frames_dir.rmdir()
    print(f"made  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
