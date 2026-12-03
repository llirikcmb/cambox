# cambox

Video analytics for the CCTV you already have. cambox takes the RTSP
streams of your IP cameras or NVR and turns them into the few alerts that
matter: someone in a closed yard, a vehicle blocking a gate, a person
loitering between parked cars, a queue building up at the counter, a
waiting room over capacity. Each alert is a 5-second clip in your Telegram
group. People and vehicle counts, queue lengths and waiting times go into a
daily summary. No new cameras, no cloud, no dashboard: one small GPU box in
the server room, built against a written client brief and measured against
it.

<p align="center"><img src="docs/img/telegram_r7.gif" width="300" alt="A Telegram group on a phone: the clip for rule R7 arrives, waiting room over the limit"></p>

*What the security officer gets: rule R7 "Waiting room: 8 people, over the
limit" arrives in the group as a 5 s clip with the zone and the people
drawn on it, about 4 s after the rule fired.*


## What it does

- **Works on your cameras.** Any camera or NVR that gives an RTSP stream
  (every ONVIF camera does). Four 1080p streams per box, video never
  leaves the building except as the alert clips.
- **Intrusion, loitering, queue and occupancy.** Draw the zones once on a
  still from the camera. Rules are "someone entered", "stayed longer than",
  "more than N people for longer than"; a line across a door or a driveway
  counts people and vehicles in and out. One alert per incident, never per
  frame. [docs/alerts.md](docs/alerts.md)
- **A clip, not a screenshot.** 5 s at 720p with the zone and the person or
  vehicle marked. Alerts queue up while Telegram is unreachable and collapse
  into one summary when too many pile up.
- **Camera tamper and offline watchdog.** A camera that stops sending frames
  is reported after 60 s; a camera that was knocked, turned or covered is
  reported with a before-and-after picture and its rules are paused until
  the view is back. Weather, light and season do not trigger it.
  [docs/health.md](docs/health.md)
- **Daily report.** Vehicles in and out, minutes with a queue, the longest
  queue, how long people stood at the counter, alerts per camera, offline
  minutes, uptime. Kept in a local SQLite history.
  [docs/operations.md](docs/operations.md)
- **A small GPU is enough.** YOLO11n + ByteTrack as TensorRT FP16 engines
  built on the box: four cameras take 10 % of an RTX 3050 Laptop.
  [docs/performance.md](docs/performance.md)
- **Deploys as one container.** `docker compose up -d` on a box with an
  NVIDIA GPU; Docker brings it back after a crash or a power cut, state
  lives in mounted directories. [docs/deploy.md](docs/deploy.md)


## See it

| | |
|---|---|
| ![A van enters the yard zone](docs/img/alert_yard.gif) | ![Waiting room over the limit](docs/img/alert_waiting.gif) |
| R1, intrusion: the zone turns red when the van enters it, 2 s before the trigger and 3 s after | R7, occupancy: more than 6 people seated for 30 s, headcount as a 3 s median |
| ![A queue of four at the counter](docs/img/alert_queue.gif) | ![Reference frame and the camera now](docs/img/view_changed.jpg) |
| R5, queue: four people at the counter for 30 s, counted in white; the barista with their back to the camera and the guests at the tables behind do not count | Tamper: the camera was re-aimed, 230 px shift, rules paused |

![Four cameras in the debug view](docs/img/cameras.jpg)

*The debug view of all four cameras (`make debug`): zones, tracks, dwell
timers, line counts and alert banners. Clockwise: service yard, parking
lot, waiting room, canteen counter.*


## Quick start

Linux with an NVIDIA GPU, Python 3.12 with [uv](https://docs.astral.sh/uv/),
`ffmpeg`, `curl`, 4 GB of disk. The cameras are public CCTV footage served
by an RTSP emulator: three from the [MEVA](https://mevadata.org) dataset,
the counter from the [Café](https://dk-kim.github.io/CAFE) dataset, both
fetched from the datasets' own servers.

```sh
git clone https://github.com/llirikcmb/cambox && cd cambox
uv sync
make streams          # fetch MediaMTX and 2 GB of footage, serve the cameras on :8554
```

In a second terminal:

```sh
make replay CAM=yard  # one clip through the pipeline, prints alerts, writes clips
make debug            # live on all cameras, watch http://localhost:8889/debug/yard
make test             # 53 tests, no GPU needed
```

For Telegram, copy `.env.example` to `.env` with your bot token and group
id, then `uv run cambox replay yard --file data/streams/yard_wait.mkv
--telegram` sends two clips to the group. `make help` lists the rest.


## Numbers

| | |
|---|---|
| Acceptance tests of the brief | all rows pass on the stand-in footage ([table](docs/performance.md#acceptance)) |
| Queue count against the dataset's own labels | exact on 64 of 78 labelled frames, mean error 0.3 people |
| Alert to Telegram message | median 4.2 s, p95 4.4 s over 45 alerts |
| Detector, 1080p frame at 1280 px input | 6.3 ms TensorRT FP16, 9.4 ms PyTorch |
| Whole box, four cameras, queue camera with the pose model | 10 % GPU, 283 MiB GPU memory, 1.1 CPU cores |
| 12 h soak, four cameras | 0 restarts, 440 alerts, memory flat after warm-up, 10 fps throughout |

Details, commands and the caveats behind each number:
[docs/performance.md](docs/performance.md).


## Documentation

- [docs/requirements.md](docs/requirements.md): the client brief the project is built against: cameras, zones, rules, health alerts, acceptance tests.
- [docs/alerts.md](docs/alerts.md): rules and episodes, clips, the Telegram queue, schedules.
- [docs/health.md](docs/health.md): offline, view changed, restart, and what the officer does with each.
- [docs/operations.md](docs/operations.md): `site.json`, the zone editor, history and summary, commands, the stand, swapping the detector.
- [docs/performance.md](docs/performance.md): benchmarks, latency, the soak test, known limitations.
- [docs/deploy.md](docs/deploy.md): production in Docker, one container with a restart policy, GPU, volumes, updates.


## Licensing

AGPL-3.0 ([LICENSE](LICENSE)), dictated by the default detector,
[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics). For a
closed deployment use an [Ultralytics Enterprise License](https://www.ultralytics.com/license)
or swap in a permissive detector and tracker (RF-DETR, YOLOX, D-FINE are
Apache-2.0); the backends are pluggable, see
[docs/operations.md](docs/operations.md). The yard, parking and waiting
room footage is from the [MEVA dataset](https://mevadata.org) (CC BY 4.0).
The counter footage is an 8-minute cut from the
[Café dataset](https://dk-kim.github.io/CAFE) (Kim et al., ECCV 2024); its
licence terms are being confirmed with the authors, so the repository
redistributes none of it: `make samples` fetches those 8 minutes of frames
from the dataset's own archive and joins them on your machine
(`scripts/get_cafe.py`). Not legal advice.
