# cambox

A demo of a CCTV analytics job: a client's brief for alerts from four
live cameras, delivered end to end and measured against it. The client is
invented, and the cameras are public CCTV recordings served as RTSP
streams, so the whole job runs again on any Linux machine with an NVIDIA
GPU.

<p align="center"><img src="docs/img/telegram_r7.gif" width="300" alt="A Telegram group on a phone: the clip for rule R7 arrives, waiting room over the limit"></p>

*What the security officer gets: rule R7 "Waiting room: 8 people, over the
limit" arrives in the group as a 5 s clip with the zone and the people
drawn on it, about 4 s after the rule fired.*


## The task

Oakfield Campus is a small training campus with about 30 IP cameras on an
NVR and one security officer per shift. Nobody watches 30 live tiles, so
incidents are found the next day. They asked for a box in the server room
that watches four of the cameras and sends a short clip to their Telegram
group when something that matters happens:

- the workshop yard: a person or vehicle at the garage doors, and a vehicle
  that waits at the gate for more than 3 minutes;
- the parking lot: a person loitering between the cars for 45 seconds, and a
  count of vehicles in and out for the day;
- the canteen counter: a queue of three or more for 30 seconds, and how
  long people stand in it;
- the waiting room: more than six people for 30 seconds, and the all-clear.

The cameras stay where they are, video stays in the building except as the
alert clips, there is one alert per incident, a daily summary with the
counts, a warning when a camera goes offline or gets moved, and 12 hours
of continuous work on a small GPU without a restart. The full brief with
the zones, thresholds and the acceptance tests the solution is checked
against: [docs/requirements.md](docs/requirements.md).


## What the solution does well

- **Runs on the existing cameras.** Any camera or NVR with an RTSP stream;
  four 1080p streams take 10 % of an RTX 3050 Laptop with YOLO11n and
  ByteTrack as TensorRT engines built on the box.
  [docs/performance.md](docs/performance.md)
- **Short clips in the messenger.** Every alert is a 5 s clip at 720p with
  a caption: which camera, which rule, what time, and the zone and the
  person or vehicle marked on the video, so the officer sees at once where
  it happened and what. Alerts queue up while Telegram is unreachable and
  collapse into one summary when too many pile up.
  [docs/alerts.md](docs/alerts.md)
- **Zones and thresholds in one file.** Drawn once with an editor on a
  still from the camera; changing them is editing `site.json` and
  restarting. One alert per incident, however long it lasts, with a
  release time, a cooldown and a 3 s median for headcounts.
- **Counts the queue from an awkward viewpoint.** The counter camera looks
  over the staff's shoulder and hides everyone's feet, so the queue zone
  judges people by the box centre, their size, their time at the counter
  and whether they face the camera (a pose model), which leaves out the
  staff and the guests seated behind the queue.
- **Camera tamper and offline watchdog.** A camera that stops sending
  frames is reported after 60 s; a camera that was knocked, turned or
  covered is reported with a before-and-after picture and its rules are
  paused until the view is back. Weather, light and season do not trigger
  it. [docs/health.md](docs/health.md)
- **Daily report from a local history.** Vehicles in and out, minutes with
  a queue, the longest queue, how long people stood at the counter, alerts
  per camera, offline minutes, uptime, from SQLite with retention.
  [docs/operations.md](docs/operations.md)
- **Measured.** Every row of the acceptance table, alert-to-message time,
  detector benchmarks and two 12-hour soak runs, with the commands that
  produced the numbers.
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
| 12 h soak, four cameras | 0 restarts, 440 alerts, memory flat after warm-up, every camera at its full rate throughout |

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
[Café dataset](https://dk-kim.github.io/CAFE) (Kim et al., ECCV 2024),
published openly for research; the demo images show frames of it, and
`make samples` fetches the footage itself from the dataset's own archive
(`scripts/get_cafe.py`). Not legal advice.
