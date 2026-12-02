# Performance, latency, soak test, limitations

Everything here was measured on the development stand: a laptop with an
RTX 3050 4 GB, four 1080p streams from the RTSP emulator at 10 fps
processing each, YOLO11n, TensorRT 10.16. The commands that produced the
numbers are given with each table.

## Acceptance

The brief's acceptance table ([requirements.md](requirements.md), section 9)
against what the box does, all from `make replay` on the same clips and
from unplugging a stream on the stand:

| camera, clip | expected | measured |
|---|---|---|
| yard, pilot clip | R1 once when the van turns into the apron at about 03:41; no R2, the van waits only 80 s for the door; nothing for the parked car on the right | R1 at 03:41, no R2, no other alert |
| yard, `yard_wait` (a 3 min pause built into the clip) | R1 at 03:41, R2 once at 06:51 | R1 at 03:41, R2 at 06:51, no second R1 or R2 |
| yard, camera re-aimed, staff member smoking in the door niche for 2 min | "view changed" at the second check (00:30), rules paused, no R1 for the smoker | view changed at 00:30 (230 px shift, 300 agreeing points), no alert |
| parking | 3 vehicles in, 1 out; R4 only if someone stays 45 s between the cars | 3 in, 1 out; longest stays 36, 25, 24, 24 s, no R4 |
| entrance | 17 people walk out through the door line in the first 20 s, one more at about 03:00; no R5; nothing from the tree branches | 18 out in 20 s (one track split in the dense stream), +1 at 03:00, no R5, nothing else |
| waiting room | R7 once at about 03:58 when the headcount stays above 6; no R8 before the clip ends | R7 at 03:58 with 8 people, no R8 |
| any camera unplugged | "offline" after 60 s, "back online" when frames return | offline reported after 63 s with the time of the last frame, back online 3 s after resume |
| process restarted | one message with the previous run's uptime | sent at start from the `runs` table |

## Detector

The detector runs as a TensorRT FP16 engine when `detector.tensorrt` is on
and `cambox export` has built the engines for the input shapes in use; a
size without an engine falls back to the PyTorch model. Engines are tied to
the GPU model, driver and TensorRT version, so they are built on the box,
not shipped. Inputs are rectangular (the short side follows the camera's
aspect ratio, rounded up to 32), the same shape PyTorch uses, so no time is
spent on padding. `make bench`, 100 frames of the parking clip:

| input | engine | median ms | p95 ms | inference ms | det/frame | GPU MiB |
|---|---|---|---|---|---|---|
| 384x640 | PyTorch FP16 | 4.6 | 5.3 | 3.0 | 34.5 | 198 |
| 384x640 | TensorRT FP16 | 2.5 | 2.8 | 1.0 | 34.4 | 222 |
| 736x1280 | PyTorch FP16 | 9.4 | 9.8 | 6.1 | 38.0 | 256 |
| 736x1280 | TensorRT FP16 | 6.3 | 6.8 | 3.1 | 38.0 | 256 |

"median ms" is the whole call from a BGR frame to boxes on the CPU; the
inference itself halves, the rest is letterboxing and NMS on the CPU and
does not change. Detections per frame are identical, so the engines are
used for the acceptance tests; the parking replay gives the same counts and
stays on both.

## The whole box

Four cameras, two of them at 1280 px input, 100 s samples of `nvidia-smi`
and `ps`:

| detector | GPU utilisation | GPU memory | process CPU | process RSS |
|---|---|---|---|---|
| PyTorch FP16 | 19 % | 351 MiB | 1.3 cores | 2.8 GB |
| TensorRT FP16 | 11 % | 233 MiB | 1.2 cores | 2.5 GB |

The CPU side is RTSP decoding (four 30 fps H.264 streams through OpenCV),
tracking and the rules; most of the RSS is the CUDA runtime and the clip
buffers.

## From the rule firing to the message in Telegram

The brief asks for under 10 s. Every delivery is logged with its timing;
`make latency` runs the box for 15 min on `yard_burst`, a 40 s loop of the
van arriving in the yard with R1 set to fire on every arrival
(`configs/latency.json`), and sums up the log. Home broadband:

| alerts | median | p95 | max | clip | queue | upload |
|---|---|---|---|---|---|---|
| 45 | 4.2 s | 4.4 s | 4.8 s | 3.3 s | 0.0 s | 0.9 s |

"clip" is the 3 s of footage after the trigger plus encoding (about 0.3 s
for 50 frames at 720p), so about 3.3 s of the total is by design; "upload"
is the Bot API call with a 1 to 2 MB file. Sending the text first and the
clip 3 s later would cut the first notice to under a second, at the price
of two messages per alert; the pilot keeps one.

## Soak test

The brief asks for 12 hours on four streams with no growth in memory and no
restarts. `make soak` runs the box as a child process against the stand and
samples it once a minute into `data/soak/<start>.csv`: RSS, anonymous
memory and the part of it swapped out, CPU of the last minute, threads,
open file descriptors, GPU memory of the process, GPU utilisation and the
disk used by clips. A crash is logged and the box is started again so the
run keeps collecting; the report counts those restarts. `make soak-report`
prints the summary and draws the chart.

The CSV shows whether memory grows; to see what grows, the harness starts
the box with `cambox run --mem-log`, which every 30 min (and on
`kill -USR1 <pid>`) writes to `data/soak/<start>.mem.jsonl` three views of
the same process: the kernel's (anonymous memory split into the main heap
and the unnamed mappings), glibc malloc's (bytes in use against bytes free
inside its arenas, via `mallinfo2`) and Python's (`tracemalloc` total and
the top source lines), plus the sizes of the box's own state (live and
removed tracks, clip buffer, Telegram queue).
`uv run tools/mem_report.py data/soak/<start>.mem.jsonl` prints the change
between the first record after warm-up and the last, split into Python
objects, native memory in use, free memory kept by the allocator and
memory outside malloc. Allocator variables in the environment, for example
`MALLOC_ARENA_MAX=2 make soak`, reach the box and are noted in the records.

![Soak chart: RSS and GPU memory, CPU and GPU utilisation, per-camera fps over 12 hours](img/soak.png)

First 12-hour run, 2026-11-30 21:10 to 09:10:

| restarts | GPU memory | threads | open fds | fps per camera | alerts | clips written | RSS |
|---|---|---|---|---|---|---|---|
| 0 | 210 MiB, flat | 138, flat | 49, flat | 10.0 mean, 8.5 min, 0 min offline | 73 | 52 MB | 2461 to 1428 MiB |

Growth is judged on anonymous memory plus swap, after the first hour of
warm-up, not on RSS. RSS is what happens to be resident: on a shared
machine the kernel evicts the clean pages of libraries that were only
needed at start-up (TensorRT deserialisation, torch import, about 670 MiB
here) and swaps out heap pages the process has not touched for hours, so
RSS can fall by a gigabyte overnight without the process freeing anything,
and a slow leak could hide under that fall. Anonymous memory plus swap only
changes when the process itself holds more or less. The first run showed
exactly that: RSS fell by a gigabyte while everything that grows in a leak
stood still. The result of the second run, with the memory metric, is added
here once it is done.

## Known limitations

**Far row of the parking lot.** The `parking` camera looks across the lot
almost level with the ground, so a person standing in the far row is hidden
behind the parked cars from the waist down and is 25 to 35 px tall in a 1080p
frame. The dwell rule R4 works reliably in the near row and in the lane
between the rows; in the far row the detector sees the person only in gaps
between cars, tracks break and the measured stay is shorter than the real
one or missing. This is a matter of camera placement, not model size: in a
replay of the stand-in clip yolo11n, yolo11s and yolo11m at 1280 px input
find the same far-row people (0.30, 0.34 and 0.35 per frame) and produce
the same stays, the larger models only with higher confidence and at 1.6x
and 3.3x the inference time. The recommendation for a real deployment is a
second camera for that lot, mounted higher or at the end of the rows so
that it looks along them and the cars do not shield the people.

**Dense crowds at a line.** The door line counted 18 people where 17 walked
out shoulder to shoulder in 20 s; at that density one track can split. The
pilot accepts counts within a few percent for the daily summary.

**Not in the pilot.** Night and infrared footage (to be measured, not
promised), face or plate recognition, recording (the NVR keeps doing that),
a web interface.
