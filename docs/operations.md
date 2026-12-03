# Configuration, history and the stand

## site.json

Everything is in one file: cameras with their RTSP URL, the reference
frame, zones, lines, landmarks and rules; `detector`, `tracker`,
`alerting`, `clips`, `health`, `report` and `telegram` settings, all with
defaults (see `src/cambox/config.py` for every field and its default).
Secrets come from the environment (`.env`). One camera of the stand:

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

`imgsz` per camera raises the detector input (the parking lot runs at 1280
for small, distant people). A zone has four optional fields for views where
people are cut off by furniture: `"anchor": "centre"` tests the box centre
instead of the feet; `min_width` and `min_height` (full-frame pixels) drop
boxes too small to be at the zone's distance; `max_dwell_seconds` drops a
track that has been inside longer than a customer ever is; `facing_camera`
counts only people whose face is turned to the camera, which takes the
people seated with their back to it out of a counter queue (this runs the
pose model `detector.pose_model` on that camera's frames). Changing zones or thresholds is editing the file
and restarting the service, nothing else; `uv run cambox check` validates it.

## Drawing zones

Zones, lines and landmarks are drawn with the editor, which also stores the
reference frame the view check compares against:

```sh
uv run tools/zone_editor.py yard --grab                 # take the reference frame from the stream
uv run tools/zone_editor.py yard --zone apron           # draw or redraw a polygon
uv run tools/zone_editor.py parking --line lot_entrance --forward in --backward out
uv run tools/zone_editor.py yard --landmark facade      # where the view check looks for key points
uv run tools/zone_editor.py yard --delete apron
```

Left click adds a point, right click removes the last one, `f` flips a
line's direction, Enter saves. Points are stored in full-frame pixels.

## History and the daily summary

Crossings, stays, alerts, health events, a per-minute sample of each
camera's processing rate and the per-minute peak and mean headcount of
every zone go to a SQLite file (`db`, default `data/cambox.db`, WAL mode).
At `report.at` (07:00) local time the box sends one message with
yesterday's numbers: vehicles in and out per line; for the counter and the
waiting room the minutes over the limit, the peak, and how many people
stayed and for how long (median and longest); alerts per rule and camera;
running time, average fps and offline minutes per camera; and the disk
used by clips. A summary missed while the
box was down is sent when it comes back, never twice; a day with no samples
is skipped. History is kept for `report.keep_days` (365) and the per-minute
samples for `report.keep_samples_days` (90); older rows are deleted at
start-up and after each summary, so the file stops growing at a few hundred
megabytes. The same text can be rebuilt for any day:

```
uv run cambox summary --date 2026-11-30
```

## Commands

`cambox check | run | replay | export | summary`; `cambox run --no-telegram`
and `cambox replay --telegram` flip the default. The Makefile wraps the
stand:

| target | what it does |
|---|---|
| `make samples` | download the footage into `data/samples/`: the MEVA clips (about 1 GB) and the counter segment from the Café archive (1.1 GB of frames, joined into one 540 MB file by `scripts/get_cafe.py`) |
| `make streams` | download MediaMTX, build the stand videos, serve the cameras on `rtsp://localhost:8554` |
| `make debug` | run on all cameras with the annotated video at `http://localhost:8889/debug/<camera>` |
| `make replay CAM=yard CLIP=yard_wait` | one clip through the pipeline, faster than real time |
| `make export` | build the TensorRT engines for the input sizes in `site.json` |
| `make bench`, `make latency`, `make soak`, `make soak-report` | the measurements in [performance.md](performance.md) |
| `make test` | the test suite |
| `make image` | build the production Docker image (see [deploy.md](deploy.md)) |

## The stand

MediaMTX plays the stand-in clips in a loop and publishes them as RTSP,
so cambox sees ordinary cameras: `yard`, `parking`, `counter`, `waiting`
always on, plus `yard_smoker`, `yard_wait`, `parking_group`, `yard_burst`
and `waiting_demo` on demand for the negative tests, the measurements and
demos (an on-demand stream starts from 0:00 when the first reader connects,
so a live run reaches R7 of the waiting room 4 min after start). The
clips are remuxed once by `scripts/build_streams.sh`; `yard_wait` (a 3 min
pause spliced in for R2) and `yard_burst` (the van's arrival on a 40 s
loop) are built from the yard footage by the same script, so the whole
stand is reproducible from a clean clone.

## Pluggable detector and tracker

The pipeline talks to the detector and the tracker through two small
protocols in `src/cambox/detect/base.py`. A new backend is one module with
a class that implements them, registered in `src/cambox/detect/__init__.py`
and selected with `detector.backend` or `tracker.backend` in `site.json`.
The tests drive the whole pipeline with a fake detector, no GPU needed.
