# cambox
Turns existing RTSP cameras into zone-based alerts with 5-second clips in Telegram. Multi-stream, YOLO11 + ByteTrack, TensorRT FP16, camera-offline watchdog, 12-hour stability benchmarks.

## Scenario

The project is built against a written client brief: a small campus with a
service yard, a parking lot, a building entrance and a visitor waiting room,
four fixed RTSP cameras, and a security officer who wants one Telegram clip
per incident instead of 30 live tiles. The brief defines the zones, the rules
with their thresholds, the health alerts and the acceptance tests; real CCTV
footage from the public MEVA dataset stands in for the cameras.

Read it here: [docs/requirements.md](docs/requirements.md).


## Alerts in Telegram

Every alert becomes one message in a Telegram group: a clip of about 5 s
(2 s before the trigger, 3 s after, 720p, with the zone and the triggering
box drawn on it) and a caption with the rule text, the camera and the local
time. Clips are also kept on disk under `data/clips/<camera>/` for 7 days or
5 GB, whichever comes first. If Telegram is unreachable, alerts queue up and
are sent oldest first when it is back; more than 10 queued alerts are
collapsed into one summary message plus the 3 most recent clips.

Setup: create a bot with `@BotFather`, add it to the group, copy
`.env.example` to `.env` and fill in the token and the group's chat id. The
box runs without Telegram when the variables are missing. The quickest check
of the bot is a replay, which sends the alerts of a stand-in clip; the long
wait at the gate produces both an R1 and an R2 clip:

```
uv run cambox replay yard --file data/streams/yard_wait.mkv --telegram
```


## Health alerts

Three things are watched besides the scenes themselves:

- **Camera offline.** No new frame for 60 s: "Camera yard is offline since
  17:48:51"; a reminder at most once an hour while it lasts; "back online
  (offline for 7 min)" when frames resume. Offline minutes also go into the
  daily summary.
- **Camera view changed.** Every 30 s the current frame is compared with the
  reference frame the zones were drawn on. ORB key points of the reference
  (inside the camera's `landmarks` polygons if any were drawn, otherwise the
  whole frame) are matched in the current frame and a homography is fitted
  with RANSAC. The decision is about geometry, never about how similar the
  pictures look: fewer than 15 agreeing points means the scene is not
  recognisable (lens covered or blinded), a motion of the image centre above
  40 px, a rotation above 2 degrees or a zoom change above 5 % means the
  camera moved. Sharpness is compared with the camera's own recent frames
  and only in daylight, so dusk and fog are not "out of focus". Two checks
  in a row switch the state; the alert carries the reference and the current
  frame side by side and tells the officer what to do (return the camera to
  its home preset, or redraw the zones if the new view is intended); the
  rules of that camera stay paused until two checks match again.
  Measured on the stand: the re-aimed `yard_smoker` clip gives 300 agreeing
  points but a 230 px shift and a 5 % zoom change; the same parking lot on
  another day, in other light and with other cars, still gives 80 to 130
  points and a shift under 9 px; synthetic tests on the yard reference with
  gamma 0.5 and 2.2, a quarter of the brightness, half the frame in shadow,
  "snow" on the ground and sensor noise all keep 700 to 1600 points and a
  shift of 0 px, while 20 px of shift, 3 degrees of rotation, 8 % of zoom,
  a blurred lens and a covered lens are each caught by their own criterion.
  Thresholds live under `health` in `site.json`.
- **Restart.** After a restart the box reports when the previous run started
  and when it was last seen alive.

## History and daily summary

Crossings, stays, alerts and a per-minute sample of each camera's processing
rate go to a SQLite file (`data/cambox.db` by default). At 07:00 local time
(`report.at` in `site.json`) the box sends one message with yesterday's
numbers: vehicles and people in and out per line, alerts per rule and
camera, running time, average fps and offline minutes per camera, and the
disk used by clips. A summary missed while the box was down is sent when it
comes back, never twice. History is kept for a year and the per-minute
samples for 90 days (`report.keep_days`, `report.keep_samples_days`), older
rows are deleted at start-up and after each summary, so the file stops
growing at a few hundred megabytes. The same text can be rebuilt for any day:

```
uv run cambox summary --date 2026-11-30
```


## Performance

The detector runs as a TensorRT FP16 engine when `detector.tensorrt` is on
and `cambox export` has built the engines for the input shapes in use; a
size without an engine falls back to the PyTorch model. Engines are tied to
the GPU model, driver and TensorRT version, so they are built on the box,
not shipped. Inputs are rectangular (the short side follows the camera's
aspect ratio, rounded up to 32), the same shape PyTorch uses, so no time is
spent on padding. Measured with `tools/bench.py` on 100 frames of the
parking clip, RTX 3050 Laptop 4 GB, YOLO11n, TensorRT 10.16:

| input | engine | median ms | p95 ms | inference ms | det/frame | GPU MiB |
|---|---|---|---|---|---|---|
| 384x640 | PyTorch FP16 | 4.6 | 5.3 | 3.0 | 34.5 | 198 |
| 384x640 | TensorRT FP16 | 2.5 | 2.8 | 1.0 | 34.4 | 222 |
| 736x1280 | PyTorch FP16 | 9.4 | 9.8 | 6.1 | 38.0 | 256 |
| 736x1280 | TensorRT FP16 | 6.3 | 6.8 | 3.1 | 38.0 | 256 |

"median ms" is the whole call from a BGR frame to boxes on the CPU; the
inference itself halves (3.0 to 1.0 ms at 640, 6.1 to 3.1 ms at 1280), the
rest is letterboxing and NMS on the CPU and does not change. Detections per
frame are identical, so the engines can be used for the acceptance tests;
the parking replay gives the same counts and stays on both.

The whole box on the stand, four 1080p cameras at 10 fps each (two of them
at 1280 px input), 100 s samples of `nvidia-smi` and `ps`:

| detector | GPU utilisation | GPU memory | process CPU | process RSS |
|---|---|---|---|---|
| PyTorch FP16 | 19 % | 351 MiB | 1.3 cores | 2.8 GB |
| TensorRT FP16 | 11 % | 233 MiB | 1.2 cores | 2.5 GB |

The CPU side is RTSP decoding (four 30 fps H.264 streams through OpenCV),
tracking and the rules; most of the RSS is the CUDA runtime and the clip
buffers (2 s of 720p frames per camera).

## Soak test

The brief asks for 12 hours on four streams with no growth in memory and no
restarts. `make soak` (or `uv run tools/soak.py --hours 12`) runs the box as
a child process against the stand and samples it once a minute into
`data/soak/<start>.csv`: RSS, anonymous memory and the part of it swapped
out, CPU of the last minute, threads, open file descriptors, GPU memory of
the process, GPU utilisation and the disk used by clips. A crash is logged
and the box is started again so the run keeps collecting; the report counts
those restarts. `make soak-report` prints the summary and draws a chart.

Growth is judged on anonymous memory plus swap, after the first hour of
warm-up, not on RSS. RSS is what happens to be resident: on a shared
machine the kernel evicts the clean pages of libraries that were only
needed at start-up (TensorRT deserialisation, torch import, about 670 MiB
here) and swaps out heap pages the process has not touched for hours, so
RSS can fall by a gigabyte overnight without the process freeing anything,
and a slow leak could hide under that fall. Anonymous memory plus swap only
changes when the process itself holds more or less. The first 12-hour run
showed exactly that: RSS went from 2461 to 1428 MiB while GPU memory
(210 MiB), threads (138), open descriptors (49) and the 10 fps of all four
cameras did not move, with 73 alerts and 0 restarts. The result of the run
with the memory metric is added here once it is done.

## Known limitations

**Far row of the parking lot.** The `parking` camera looks across the lot
almost level with the ground, so a person standing in the far row is hidden
behind the parked cars from the waist down and is 25 to 35 px tall in a 1080p
frame. The dwell rule R4 works reliably in the near row and in the lane
between the rows; in the far row the detector sees the person only in gaps
between cars, tracks break and the measured stay is shorter than the real
one or missing. This is a matter of camera placement, not model size:
in a replay of the stand-in clip yolo11n, yolo11s and yolo11m at 1280 px
input find the same far-row people (0.30, 0.34 and 0.35 per frame) and
produce the same stays, the larger models only with higher confidence and at
1.6x and 3.3x the inference time. The recommendation for a real
deployment is a second camera for that lot, mounted higher or at the end of
the rows so that it looks along them and the cars do not shield the people.


## Licensing

This project is licensed under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)). The licence is dictated by the default detector, [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; for a closed-source deployment you need either an [Ultralytics Enterprise License](https://www.ultralytics.com/license) or a detector under a permissive licence (RF-DETR, YOLOX, D-FINE are Apache-2.0). The pipeline talks to the detector and the tracker through two small protocols in `src/cambox/detect/base.py`; a new backend is one module with a class that implements them, registered in `src/cambox/detect/__init__.py` and selected with `detector.backend` in `site.json`. Note that the default tracker (ByteTrack) is also the ultralytics implementation, so a permissive deployment needs both replaced. Sample footage is from the [MEVA dataset](https://mevadata.org) (CC BY 4.0). Not legal advice.