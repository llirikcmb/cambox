# cambox

Turns existing RTSP cameras into zone-based alerts with 5-second clips in
Telegram. Four 1080p streams on one small GPU box, built against a written
client brief and measured against it.

<p align="center"><img src="docs/img/telegram_r7.gif" width="300" alt="A Telegram group on a phone: the clip for rule R7 arrives, waiting room over the limit"></p>

*What the officer gets: rule R7 "Waiting room: 8 people, over the limit"
arrives in the group as a 5 s clip with the zone and the people drawn on
it, about 4 s after the rule fired.*


## What it does

- **Zones, lines, rules.** Draw polygons and lines once; rules are
  `enter`, `dwell` and `crowd`, lines count crossings. One alert per
  episode, never per frame. [docs/alerts.md](docs/alerts.md)
- **A clip, not a screenshot.** 5 s at 720p with the zone and the box drawn
  on it; alerts queue up when Telegram is down and collapse into a summary
  when too many pile up.
- **Camera watchdog.** Offline after 60 s without frames; view changed
  (knocked, turned, covered) judged by landmark geometry, so weather and
  season do not trigger it; a restart notice. [docs/health.md](docs/health.md)
- **Daily summary from SQLite.** Counts, alerts, uptime and offline minutes
  per camera at 07:00, with retention. [docs/operations.md](docs/operations.md)
- **Small GPU is enough.** YOLO11n + ByteTrack, TensorRT FP16 engines built
  on the box: four cameras at 10 fps take 11 % of an RTX 3050 Laptop.
  [docs/performance.md](docs/performance.md)
- **Deploys as one container.** `docker compose up -d` on a box with an
  NVIDIA GPU; Docker brings it back after a crash or a power cut, state
  lives in mounted directories. [docs/deploy.md](docs/deploy.md)


## See it

| | |
|---|---|
| ![A van enters the yard zone](docs/img/alert_yard.gif) | ![Waiting room over the limit](docs/img/alert_waiting.gif) |
| R1: the zone turns red when the van enters it, 2 s before the trigger and 3 s after | R7: more than 6 people seated for 30 s, headcount as a 3 s median |
| ![Door line counting people out](docs/img/entrance_door.gif) | ![Reference frame and the camera now](docs/img/view_changed.jpg) |
| R6: the door line counts 17 people leaving in 20 s | "View changed": the camera was re-aimed, 230 px shift, rules paused |

![Four cameras in the debug view](docs/img/cameras.jpg)

*The debug view of all four cameras (`make debug`): zones, tracks, dwell
timers, line counts and alert banners.*


## Quick start

Linux with an NVIDIA GPU, Python 3.12 with [uv](https://docs.astral.sh/uv/),
`ffmpeg`, `curl`, 3 GB of disk. The cameras are public CCTV footage from the
[MEVA](https://mevadata.org) dataset, served by an RTSP emulator.

```sh
git clone https://github.com/llirikcmb/cambox && cd cambox
uv sync
make streams          # fetch MediaMTX and 1 GB of footage, serve four cameras on :8554
```

In a second terminal:

```sh
make replay CAM=yard  # one clip through the pipeline, prints alerts, writes clips
make debug            # live on all four, watch http://localhost:8889/debug/yard
make test             # 42 tests, no GPU needed
```

For Telegram, copy `.env.example` to `.env` with your bot token and group
id, then `uv run cambox replay yard --file data/streams/yard_wait.mkv
--telegram` sends two clips to the group. `make help` lists the rest.


## Numbers

| | |
|---|---|
| Acceptance tests of the brief | all rows pass on the stand-in footage ([table](docs/performance.md#acceptance)) |
| Alert to Telegram message | median 4.2 s, p95 4.4 s over 45 alerts |
| Detector, 1080p frame at 1280 px input | 6.3 ms TensorRT FP16, 9.4 ms PyTorch |
| Whole box, four cameras | 11 % GPU, 233 MiB GPU memory, 1.2 CPU cores |
| 12 h soak, four cameras | 0 restarts, GPU memory, threads and fds flat, 10 fps throughout |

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
[docs/operations.md](docs/operations.md). Sample footage is from the
[MEVA dataset](https://mevadata.org) (CC BY 4.0). Not legal advice.
