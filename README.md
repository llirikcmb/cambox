# cambox

Turns existing RTSP cameras into zone-based alerts with 5-second clips in
Telegram. Four 1080p streams on one small GPU box: YOLO11 + ByteTrack,
TensorRT FP16, zone and line rules with one message per incident, a camera
watchdog, a daily summary from SQLite, and a 12-hour soak test to prove it
stays up.

![Alert clip: a van enters the yard zone, the clip the officer gets in Telegram](docs/img/alert_yard.gif)

*The Telegram clip for rule R1: the apron zone turns red when the van enters
it, 2 s before the trigger and 3 s after, with the caption "Yard: vehicle at
the garage doors, yard, 12:44:21".*

![Debug view of the four cameras with zones, tracks, dwell timers and alert banners](docs/img/cameras.jpg)

*The debug view of the four stand cameras (`make debug`, watched in a
browser): the yard with R1 firing, the parking lot with its entrance line
and 36 tracked vehicles, the entrance with the door line counting people
out, the waiting room with R7 at 8 people and the time each person has been
seated.*


## What it does

- **Rules on zones and lines.** Polygons and lines are drawn once on a
  reference frame with a small editor. Rules are `enter` (someone is in the
  zone), `dwell` (someone has been in it for N seconds) and `crowd` (more
  than N people for M seconds, with an all-clear); lines count crossings in
  both directions. One alert per episode, with hold, release and cooldown so
  flicker never spams the group; a rule can have a daily schedule.
- **A clip, not a screenshot.** Every alert is a 5 s 720p clip with the zone
  and the triggering box drawn on it, delivered in about 4 s. Clips queue up
  when Telegram is unreachable and are collapsed into a summary when too
  many pile up.
- **Health alerts.** Camera offline after 60 s without frames; camera view
  changed (knocked, turned, covered, blinded), judged by landmark geometry
  rather than by how the picture looks, so weather and season do not
  trigger it; a restart notice.
- **History and a daily summary.** Crossings, stays, alerts and per-minute
  processing rates go to SQLite; at 07:00 one message with yesterday's
  numbers; retention keeps the file at a few hundred megabytes.
- **Runs on a 4 GB GPU.** Four 1080p streams at 10 fps each take 11 % of an
  RTX 3050 Laptop with TensorRT FP16 engines built on the box, 2.5 GB RSS
  and about one CPU core.
- **Measured, not promised.** Acceptance tests on public CCTV footage,
  detector benchmarks, delivery latency and a 12-hour soak run are in this
  README with the commands that produced them.


## How it works

```
 RTSP camera  ──►  decode, 10 fps  ──►  YOLO11n (TensorRT FP16)  ──►  ByteTrack
      (one thread per camera)                                           │
                                                                        ▼
                     zones: who is inside and for how long    lines: who crossed, which way
                                  │                                     │
                                  ▼                                     ▼
                     rules R1..R8 as episodes                SQLite history ──► daily summary
                      (hold, release, cooldown)                                  at 07:00
                                  │
                                  ▼
                     clip recorder (2 s before, 3 s after)  ──►  Telegram queue (retry, collapse)
                                                                         ▲
                     watchdog: offline, view changed, restart  ──────────┘
```

Each camera runs in its own thread: an RTSP reader that always keeps the
latest frame (dropping is fine, falling behind is not), the detector, the
tracker, then zones, lines and rules on the tracks. The detector and the
tracker sit behind two small protocols, so another model or tracker is one
module and a config line. The configuration is one `site.json`; secrets
come from the environment.

The project is built against a written client brief with four cameras on a
small campus, eight rules with thresholds, health alerts and acceptance
tests: [docs/requirements.md](docs/requirements.md). Real CCTV footage from
the public [MEVA](https://mevadata.org) dataset stands in for the cameras,
replayed through an RTSP server so that cambox sees ordinary cameras.


## Quick start

You need Linux with an NVIDIA GPU and driver, Python 3.12 with
[uv](https://docs.astral.sh/uv/), `ffmpeg`, `curl`, and about 3 GB of disk
for the footage. Without a GPU everything still runs on the CPU, slowly.

```sh
git clone https://github.com/llirikcmb/cambox && cd cambox
uv sync
make streams          # downloads MediaMTX and 1 GB of MEVA clips, builds the
                      # stand videos, serves four fake cameras on rtsp://localhost:8554
```

In a second terminal:

```sh
make replay CAM=yard  # 10 min of the yard clip through the pipeline, faster than
                      # real time; prints crossings, stays and alerts, writes clips
                      # to data/clips/yard/ and an annotated video to data/debug/
make debug            # live on all four cameras; watch http://localhost:8889/debug/yard
make test             # 42 tests, no GPU needed
```

The YOLO11n weights are downloaded on first use into `models/`. For
Telegram, create a bot with `@BotFather`, add it to a group, copy
`.env.example` to `.env` and fill in the token and chat id; then

```sh
uv run cambox replay yard --file data/streams/yard_wait.mkv --telegram
```

sends the R1 and R2 clips of the long gate wait to the group. `make export`
builds the TensorRT engines for the input sizes in `site.json` (a few
minutes, once per GPU); until then the PyTorch model is used. `make help`
lists everything else.


## Results on the stand-in footage

The brief's acceptance table ([section 9](docs/requirements.md)) against
what the box does, all from `make replay` on the same clips:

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

Where the detector falls short is written down below, under Known
limitations.


## Alerts in Telegram

Every alert becomes one message in a Telegram group: a clip of about 5 s
(2 s before the trigger, 3 s after, 720p, with the zone and the triggering
box drawn on it) and a caption with the rule text, the camera and the local
time. Clips are also kept on disk under `data/clips/<camera>/` for 7 days or
5 GB, whichever comes first. If Telegram is unreachable, alerts queue up and
are sent oldest first when it is back; more than 10 queued alerts are
collapsed into one summary message plus the 3 most recent clips.

Rules produce one alert per episode. An episode starts when the condition
becomes true (for `crowd`, when it has held for the configured time), ends
when it has been false for 30 s, and the rule stays silent for 60 s after an
alert; a track younger than 1 s is ignored. The headcount for `crowd` is a
3 s median, so a person the detector drops for a few frames does not reset
the timer. All three numbers live under `alerting` in `site.json` and can
be overridden per rule.

A rule can be limited to a daily window with `"schedule": "18:00-07:00"`
(local time, may cross midnight). Outside the window the rule is off:
nothing fires, and an episode still open when the window closes ends
without a message. The pilot rules run around the clock. A replay applies
schedules only when told what time the file starts at, with `--clock 19:30`.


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
spent on padding. Measured with `make bench` on 100 frames of the parking
clip, RTX 3050 Laptop 4 GB, YOLO11n, TensorRT 10.16:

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

**From the rule firing to the message in Telegram** (the brief asks for
under 10 s). Every delivery is logged with its timing; `make latency` runs
the box for 15 min on `yard_burst`, a 40 s loop of the van arriving in the
yard with R1 set to fire on every arrival (`configs/latency.json`), and
sums up the log. On the stand, home broadband:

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

![Soak chart: RSS and GPU memory, CPU and GPU utilisation, per-camera fps over 12 hours](docs/img/soak.png)

First 12-hour run, 2026-11-30 21:10 to 09:10, four cameras, TensorRT:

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


## Configuration

Everything is in one `site.json`: cameras with their RTSP URL, the
reference frame, zones, lines, landmarks and rules; detector, tracker,
alerting, clips, health, report and Telegram settings with defaults for
all of them. One camera of the stand:

```json
{
  "id": "yard",
  "rtsp_url": "rtsp://localhost:8554/yard",
  "reference_frame": "configs/reference/yard.jpg",
  "zones": [
    {"name": "apron", "polygon": [[11, 1066], [10, 868], [304, 756], [650, 787],
                                  [832, 678], [1427, 751], [1391, 1075]],
     "watch": ["person", "vehicle"]}
  ],
  "rules": [
    {"id": "R1", "type": "enter", "zone": "apron",
     "text": "Yard: {kind} at the garage doors"},
    {"id": "R2", "type": "dwell", "zone": "apron", "watch": ["vehicle"], "seconds": 180,
     "text": "Yard: vehicle waiting at the gate for {duration}"}
  ]
}
```

Zones, lines and landmarks are drawn with the editor, which also stores the
reference frame the view check compares against:

```sh
uv run tools/zone_editor.py yard --grab                 # take the reference frame from the stream
uv run tools/zone_editor.py yard --zone apron           # draw or redraw a polygon
uv run tools/zone_editor.py parking --line lot_entrance --forward in --backward out
uv run tools/zone_editor.py yard --landmark facade      # where the view check looks for key points
```

Changing zones or thresholds is editing `site.json` and restarting the
service, nothing else. `uv run cambox check` validates the file.


## Project layout

```
src/cambox/
  app.py            pipeline per camera, camera workers, run and replay
  config.py         site.json model (pydantic) with validation
  detect/           Detector and Tracker protocols, ultralytics backend (YOLO11, ByteTrack), TensorRT export
  rules/            zone occupancy and dwell, line crossings, alert rules and episodes
  clips.py          ring buffer and clip encoding, retention
  notify.py         Telegram queue with retries, burst collapse and delivery timing
  health.py         offline watchdog, view check by landmarks and homography
  store.py          SQLite history; report.py: daily summary and its scheduler
  debug/            annotated video for MediaMTX or a file
  stream/           RTSP and file readers
tools/              zone editor, detector benchmark, soak harness and report, latency measurement
configs/            site.json, latency.json, mediamtx.yml, stream lists, reference frames
scripts/            get MediaMTX, get the MEVA clips, build the stand videos, publish a stream
docs/               the brief and the images above
tests/              42 tests; the pipeline is driven by a fake detector, no GPU needed
```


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

**Dense crowds at a line.** The door line counted 18 people where 17 walked
out shoulder to shoulder in 20 s; at that density one track can split. The
pilot accepts counts within a few percent for the daily summary.

**Not in the pilot.** Night and infrared footage (to be measured, not
promised), face or plate recognition, recording (the NVR keeps doing that),
a web interface. A Docker image for deployment is the next step.


## Licensing

This project is licensed under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)). The licence is dictated by the default detector, [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; for a closed-source deployment you need either an [Ultralytics Enterprise License](https://www.ultralytics.com/license) or a detector under a permissive licence (RF-DETR, YOLOX, D-FINE are Apache-2.0). The pipeline talks to the detector and the tracker through two small protocols in `src/cambox/detect/base.py`; a new backend is one module with a class that implements them, registered in `src/cambox/detect/__init__.py` and selected with `detector.backend` in `site.json`. Note that the default tracker (ByteTrack) is also the ultralytics implementation, so a permissive deployment needs both replaced. Sample footage is from the [MEVA dataset](https://mevadata.org) (CC BY 4.0). Not legal advice.
