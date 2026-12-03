# Client brief: Oakfield Campus perimeter alerts

> This is a fictional brief written in the style of real small-business
> requests for CCTV analytics. The site, the client and the thresholds are
> invented; the footage is real: three cameras come from the public
> [MEVA dataset](https://mevadata.org) (CC BY 4.0), the canteen counter
> from the [Café dataset](https://dk-kim.github.io/CAFE) (Kim et al., ECCV
> 2024). The brief is the single source of truth for zones, rules and
> acceptance tests in this repository.

## 1. Who we are and what we need

Oakfield Campus is a small training campus: a few office buildings, a
workshop with a service yard, a parking lot, a canteen and a visitor
waiting room. We have about 30 IP cameras (RTSP, 1080p) recorded by an NVR
and one security officer per shift. Nobody watches 30 live tiles, so
incidents are found the next day, if at all.

We want a box in the server room that watches a handful of cameras and sends
a short video clip to our Telegram group when something that matters happens.
We also want a few numbers we do not have today: how many vehicles use the
lot, how long the queue at the canteen counter gets at lunch and how long
people stand in it, how full the waiting room is. We do not want a new NVR,
a cloud subscription or a web dashboard. We want fewer, better alerts.

Constraints we care about:

- Cameras stay where they are. No new cameras, no re-cabling. The box takes
  the existing RTSP streams.
- Alerts go to a Telegram group the officer already reads on the phone.
- Video must not leave the building except as the short alert clips.
- One alert per incident. If the system pings us every second while a car
  sits at the gate, we will mute it within a day.
- Cameras used for rules are fixed. If someone moves a camera, we want to be
  told, not to receive wrong alerts.

## 2. Cameras in scope

Four cameras for the pilot. Names are ours; the last column tells which
public recording stands in for each camera during development.

| Camera id | Location | View | Stand-in footage |
|---|---|---|---|
| `yard` | Workshop service yard | Top-down on two garage doors, a loading apron in front of them, a staff door in a niche to the right, a road along the bottom of the frame | MEVA `2018-03-05.10-25-00.10-30-00.hospital.G301`, `2018-03-05.10-30-00.10-35-00.hospital.G301` |
| `parking` | Main parking lot | Wide view across two rows of parked cars; the shared access road runs along the top of the frame behind the far row | MEVA `2018-03-07.16-50-06.16-55-06.school.G424` |
| `counter` | Canteen, service counter | Mounted above the cash desk behind the staff, looking over their shoulder at the customers in front of the counter; the tables of the room start right behind them and fill the rest of the frame | Café place B, video 6, 43:30 to 51:20 (`cafe_vid6_4330-5120`, 5 fps, fetched by `scripts/get_cafe.py`) |
| `waiting` | Visitor waiting room | Indoor, ceiling corner view of benches and the entrance door | MEVA `2018-03-07.16-50-00.16-55-00.bus.G331` |

Extra footage kept for negative tests (same cameras, other days):

| Purpose | Clip |
|---|---|
| `yard`, staff member smoking in the door niche for two minutes, must not alert; camera angle differs slightly from the pilot clips, must trigger the "view changed" check | `2018-03-07.16-50-07.16-55-07.hospital.G301` |
| `parking`, group of six people crossing the lot, one car arriving | `2018-03-05.10-25-00.10-30-00.school.G424` |
| `yard`, a vehicle waiting at the gate for more than 3 min, for R2. MEVA has no such stay, so `scripts/build_streams.sh` makes one from the pilot footage: the 6 s in which nothing moves (the van stands alone, the niche door has closed behind the driver, the garage door has not started to open) are repeated 30 times, the rest of the clip is unchanged | `yard_wait`, built from `2018-03-05.10-25-00.10-30-00.hospital.G301` |

## 3. Zones

A zone is a polygon drawn on the camera image. A line is a segment with a
direction. Exact pixel coordinates live in `configs/site.json`; this section
says what each zone means so that whoever redraws it knows the intent.

### `yard`

- **Zone `apron`**: the concrete area directly in front of the two garage
  doors plus the short dead-end driveway in the bottom left corner that
  leads to it. The driveway serves only the yard, so anything on it is
  heading for the doors or blocking the way out, and a car parked there
  would block the gate. Excludes the staff door niche on the right (people
  smoking there must not count) and the parking spot by the niche.

### `parking`

- **Line `lot_entrance`**: across the driveway in the top right corner
  where vehicles turn from the ring road into the lot, a little before the
  turn so that two cars following each other do not overlap on the line.
  This lot and the neighbouring one form a ring road, most of which is out
  of view, so this driveway is where every arriving or leaving vehicle is
  seen. The line counts vehicles only; the staff in high-visibility vests
  who stand around it are ignored. Forward direction is "in", towards the
  lot. On every line the arrow in the editor points the way people or
  vehicles enter.
- **Zone `rows`**: the two rows of parked cars and the lane between them.

### `counter`

- **Zone `desk`**: the strip in front of the counter where customers stand
  to order and wait, from the left edge of the frame (the tail of a long
  queue goes there) to the till, and in depth from the counter to the
  first row of tables. The camera looks over the staff's shoulder, so the
  counter hides everyone's feet: the zone counts a person by the centre of
  their box, not the feet, ignores boxes too small to be at the counter's
  distance (the tables behind), ignores anyone who has been inside for
  longer than a customer ever is (3 min) and counts only people facing the
  camera, which leaves out the staff and the guests seated with their back
  to the queue. The staff behind the counter are never counted.

### `waiting`

- **Zone `seating`**: the floor area with benches, excluding the doorway.

## 4. Rules

All thresholds are configurable in `site.json`; the values below are what we
want for the pilot.

| Id | Camera | Rule | Threshold | Alert text (example) |
|---|---|---|---|---|
| R1 | `yard` | A person or vehicle enters `apron` | immediate, after the track is at least 1 s old | "Yard: vehicle at the garage doors" |
| R2 | `yard` | A vehicle stays inside `apron` | longer than 3 min (a normal arrival waits 1 to 2 min for the door to open and must not alert) | "Yard: vehicle waiting at the gate for 3 min" |
| R3 | `parking` | A vehicle crosses `lot_entrance` | per crossing, counted in both directions | no alert; counts go to the daily summary |
| R4 | `parking` | A person stays inside `rows` | longer than 45 s | "Parking: person between cars for 45 s" |
| R5 | `counter` | N or more people inside `desk` (the queue at the counter) | N = 3, sustained for 30 s | "Counter: queue of 4" |
| R6 | `counter` | The queue drops back below N | sustained for 60 s after R5 | "Counter: queue is down to 1" |
| R7 | `waiting` | More than N people inside `seating` | N = 6, sustained for 30 s | "Waiting room: 7 people, over the limit" |
| R8 | `waiting` | Occupancy drops back below N | sustained for 60 s after R7 | "Waiting room: back to normal (4 people)" |

Rule behaviour that applies to every rule:

- **One alert per episode.** An episode starts when the condition becomes
  true and ends when it has been false for the release time (default 30 s).
  Re-entering within the release time does not create a new alert.
- **Cooldown.** After an alert, the same rule on the same zone is silent for
  60 s even if a new episode starts.
- **Debounce.** A track has to exist for at least 1 s (configurable) before
  it can trigger anything, to ignore one-frame detections.
- **Headcount smoothing.** For R5/R6 and R7/R8 the number of people is the
  median over the last 3 s, so that one person the detector misses for a few
  frames does not reset the 30 s timer.
- **Anchor point.** "Inside a zone" is decided by the bottom centre of the
  bounding box (the feet or the wheels), not the box centre. The counter
  camera is the exception: the counter hides the feet, so its zone tests the
  box centre, ignores boxes too small to be a person at the counter and
  counts only people facing the camera, which leaves out the guests seated
  behind the queue with their back to it.
- **Schedule (optional).** A rule can be limited to a time window, for
  example 18:00 to 07:00. For the pilot all rules are active around the
  clock so that the daytime footage exercises them.

## 5. Alerts

Every alert is one Telegram message to the configured group:

- a video clip of about 5 s: 2 s before the trigger, 3 s after, with the
  zone and the triggering box drawn on it;
- a caption: camera name, rule text, local time, and for dwell rules the
  measured duration;
- alerts are queued if Telegram is unreachable and sent when the connection
  is back, oldest first; a burst of more than 10 queued alerts is collapsed
  into one summary message plus the 3 most recent clips.

## 6. Health alerts

- **Camera offline.** No decodable frames from a camera for 60 s: send
  "Camera `yard` is offline since 14:02". When frames resume: "Camera `yard`
  is back online (offline for 7 min)". Repeat the offline reminder at most
  once per hour while it lasts.
- **Camera view changed.** Every 30 s compare the current frame with the
  reference frame saved when the zones were drawn. If the scene has shifted
  by more than the configured threshold, or the frame is covered or out of
  focus: send "Camera `yard`: view has changed" with the reference and the
  current frame side by side, and pause the rules on that camera until the
  view matches the reference again.
  The comparison must not react to weather, season, time of day or objects
  that come and go (parked cars, snow, leaves); it must look at fixed
  structure such as building corners, gates and fences. Where a scene has
  little of it, the installer can mark the parts of the frame to use
  (`landmarks` in `site.json`, drawn with the zone editor).
  What the officer does with the message: the picture shows the reference
  on the left and the camera now on the right. If the camera was knocked or
  turned, return it to its home position (the preset on the camera or the
  NVR, usually "Home" or preset 1); the rules resume on their own once the
  view matches again. If the new position is wanted, the zones must be
  redrawn on the new view (zone editor with `--grab`, which also stores the
  new reference frame) and the service restarted. There is nothing to
  "confirm" in the chat; the box re-arms itself from the picture.
- **Box health.** If the process restarts, send one message after it comes
  back with the uptime before the restart.

## 7. Daily summary

At 07:00 local time (configurable) send one message with yesterday's numbers:

- `parking`: vehicles in, vehicles out (R3);
- `counter`: minutes with a queue of 3 or more and the longest queue of the
  day; how many people stood at the counter and for how long (median and
  longest time from arriving at the counter to leaving it);
- `waiting`: the same for the waiting room (minutes over the limit, peak,
  time spent);
- per camera: number of alerts by rule, minutes offline;
- for the box: uptime, average FPS per camera, disk used by clips.

Counts and events are stored locally in SQLite so the summary can be rebuilt
and so that we can export the history later.

## 8. Hardware and performance

- Development runs on a laptop with an NVIDIA RTX 3050 (4 GB). The field box
  will be an NVIDIA Jetson or a small PC with a GPU; the code must not assume
  more than 4 GB of GPU memory.
- Four 1080p streams at 25 to 30 FPS in. Each stream is processed at 10 FPS
  or better after decoding; dropping frames is fine, falling behind is not.
  (The counter's stand-in footage is 5 FPS, so on the stand that camera
  runs at 5.)
- From the moment a rule fires to the Telegram message: under 10 s on a
  normal connection.
- 12 hours of continuous operation on four streams with no growth in memory
  use and no restarts.
- Clips are kept for 7 days or up to 5 GB, whichever comes first, oldest
  deleted first. The box must never fill its disk.
- Configuration lives in one `site.json`; secrets (Telegram token) in the
  environment. Editing `site.json` and restarting the service is the only
  procedure we need for changing zones or thresholds.

## 9. Acceptance on the stand-in footage

Timestamps are offsets inside the clip, give or take 10 s. These are the
events the pilot must produce, and the ones it must not.

| Camera, clip | Expected | Must not happen |
|---|---|---|
| `yard`, `2018-03-05.10-25-00` | R1 fires once when the white minivan turns into the driveway and enters `apron` at about 03:41 | no R2: the van waits about 80 s for the door, which is a normal arrival; no second R1 while the van stands still; no alert for the parked car on the right |
| `yard`, `yard_wait` | R1 at about 03:41 as above; R2 fires once at about 06:51, 3 min after the van came to rest in `apron` | no second R2 while the van keeps standing; nothing after it has driven in |
| `yard`, `2018-03-05.10-30-00` | nothing after the door closes at about 00:50 | no alerts for the whole remaining 4 min |
| `yard`, `2018-03-07.16-50-07` | "view changed" health alert at the second check (00:30; the scene is shifted by about 230 px against the reference); rules paused for the whole clip | no R1 for the person in the door niche |
| `parking`, `2018-03-07.16-50-06` | R3 counts 3 vehicles in (about 01:29, 01:33, 04:17) and 1 out (about 00:35); R4 fires if any person stays in `rows` longer than the threshold (measured stays: 36 s at 00:54, 25 s at 01:26, 24 s at 02:20, 24 s at 00:12) | no R3 counts for the staff standing on the driveway or for a car stopping and jittering on the line; no R4 for people walking straight through |
| `counter`, Café video 6 from 43:30 | R5 fires at about 03:55 when four people stand at the counter for 30 s; R6 at about 05:16 once the counter has been empty for 60 s; R5 again at about 07:29 with three people at the counter and a group seated at the table right behind them | the staff behind the counter never count; the seated guests behind the queue never count; no second R5 while the same queue keeps standing |
| `waiting`, `2018-03-07.16-50-00` | R7 fires once at about 03:58 when the headcount in `seating` stays above 6 (the room has 6 to 10 people, most of the time 6 or 7; from about 03:30 on 8 or more); no R8 before the clip ends | R7 must not flap: at most one R7/R8 pair per 5 min clip |

Health checks on the stand:

- Stop the `yard` stream for 90 s: one offline alert after 60 s, one back
  online alert after the stream returns (verified on the stand by pausing
  the RTSP publisher: "offline since 17:48:51" came 63 s after the last
  frame, "back online (offline for 1 min)" 3 s after the publisher resumed).
- Replace the `yard` stream with the 2018-03-07 clip: one "view changed"
  alert within 60 s, no R1/R2 while it plays.
- Restart the service: one "cambox restarted" message with the previous
  run's start and last-seen time.

## 10. Out of scope for the pilot

- Face recognition, licence plates, identification of any kind.
- Recording. The NVR keeps doing that.
- Night and infrared footage. Pilot cameras are indoor or daylight; night
  performance is to be measured, not promised.
- Any web interface. Telegram and `site.json` are the interface.
