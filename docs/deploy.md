# Deployment

The box runs as one Docker container that Docker itself restarts after a
crash, a reboot or a power cut. Everything that must survive (history,
clips, weights, TensorRT engines, configuration, secrets) lives in
directories mounted from the host, so the image can be rebuilt or updated
at any time without losing anything.

## Host

- Linux on x86_64 with an NVIDIA GPU (4 GB is enough for four 1080p
  cameras) and the NVIDIA driver installed. Jetson (aarch64) needs
  different torch and TensorRT wheels and is not covered by this image.
- Docker Engine with the Compose plugin, enabled at boot
  (`systemctl enable docker`), and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  Docker 25 and later picks the GPU up through the toolkit's CDI
  specification (`docker info` lists `nvidia.com/gpu=all` under
  "Discovered Devices"); if it is missing, generate it with
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`. Older
  Docker needs the runtime registered instead:
  `sudo nvidia-ctk runtime configure --runtime=docker`, then restart
  Docker. Either way, check with
  `docker run --rm --gpus all python:3.12-slim nvidia-smi`.
- Network access to the cameras (RTSP, usually port 554) and to
  `api.telegram.org`. Nothing listens inbound and nothing else goes out:
  the usage telemetry that ultralytics has on by default is disabled in
  the code.
- Disk for the image (about 12 GB, almost all of it the CUDA, cuDNN and
  TensorRT libraries that come with the Python wheels) and what you allow
  for clips (`clips.max_gb`, 5 by default).

## Install

```sh
git clone https://github.com/llirikcmb/cambox /opt/cambox && cd /opt/cambox
cp .env.example .env            # bot token, chat id; add TZ=Europe/Helsinki or your zone
$EDITOR configs/site.json       # cameras, zones, rules (see below)
docker compose up -d --build
docker compose logs -f
```

The first start takes a few minutes: the image is built, the YOLO11n
weights are downloaded into `models/` and, with `detector.tensorrt` on, the
TensorRT engines for the input sizes in `site.json` are built there too
(they are specific to this GPU, driver and TensorRT version, so they are
never shipped). From then on a restart takes seconds. A restart is reported
in the Telegram group with the uptime of the previous run.

`TZ` matters: captions, rule schedules and the 07:00 summary use the
container's local time, which is UTC unless `.env` says otherwise. The
container runs as uid 1000 so that everything it writes under `data/` and
`models/` belongs to the user who installed it; if that user has another
id, put `CAMBOX_UID` and `CAMBOX_GID` into `.env`.

## Zones and the reference frame

`site.json` and the reference frames live in `configs/`, mounted read-only
into the container. Zones are drawn with the editor on a machine with a
display and `uv` (any laptop that can reach the cameras):

```sh
uv run tools/zone_editor.py yard --grab        # take the reference frame from the camera
uv run tools/zone_editor.py yard --zone apron  # draw the polygons, lines, landmarks
```

then copy `configs/` to the box and `docker compose restart cambox`.
Changing a threshold is the same: edit, restart. `docker compose run --rm
cambox check` validates the file before a restart.

## Day to day

| task | command |
|---|---|
| logs | `docker compose logs -f --tail 200` |
| is it alive | `docker compose ps` shows `healthy` while the heartbeat in the history is under 3 min old |
| yesterday's summary again | `docker compose run --rm cambox summary --date 2026-11-30` |
| update | `git pull && docker compose up -d --build` |
| new GPU or driver | `rm models/*.engine` and restart; the engines are rebuilt |
| stop for maintenance | `docker compose down` (the restart policy does not bring it back until `up`) |

Clips are under `data/clips/<camera>/` for `clips.keep_days` days or
`clips.max_gb`, oldest deleted first; the history is `data/cambox.db`
(SQLite, safe to copy while running). Container logs are rotated by Docker
(5 files of 20 MB).

## Power cut

Docker starts at boot and the container has `restart: unless-stopped`, so
the box comes back on its own with the same history. The SQLite file is in
WAL mode and survives an abrupt stop; a clip that was being written is
lost. The first message after the restart says when the previous run was
last seen alive.

## The stand in Docker

For a demo or a test box without real cameras, the RTSP emulator runs next
to cambox from the same repository. Fetch the footage and build the stand
videos on the host once (they need `ffmpeg` and `curl`), then start both:

```sh
make streams-build
docker compose -f compose.yaml -f compose.stand.yaml up -d --build
```

The emulated cameras are on `rtsp://localhost:8554/<camera>` and the
annotated video at `http://localhost:8889/debug/<camera>`.
