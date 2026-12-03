# Rules, clips and Telegram

How an event in the picture becomes one message in the group. The rules
themselves (R1 to R8, thresholds, texts) are in the brief,
[requirements.md](requirements.md), section 4.

## Rules

A rule is bound to a zone and reacts to the kinds of objects it watches
(`person`, `vehicle`; a car, truck or bus is a vehicle). Three types:

| type | fires when | example |
|---|---|---|
| `enter` | a watched object is inside the zone | R1, a vehicle at the garage doors |
| `dwell` | a watched object has been inside for `seconds` | R2 (vehicle, 180 s), R4 (person, 45 s) |
| `crowd` | more than `limit` watched objects are inside for `seconds`; an all-clear follows when the count has been back under the limit for `clear_seconds` | R5 (a queue of 3 or more at the counter for 30 s) and R6; R7 (more than 6 in the waiting room for 30 s) and R8 |

"Inside" is decided by the bottom centre of the box, the point where the
object touches the ground. A zone can test the box centre instead
(`"anchor": "centre"`) where the feet are hidden, as at a service counter;
such a zone also drops boxes below `min_width` / `min_height` pixels (people
further away, seen through the zone), with `max_dwell_seconds` people who
have stood or sat there for longer than that, and with `facing_camera`
people whose face is not turned to the camera (seated behind the queue
with their back to it; a pose model decides, see
[operations.md](operations.md)). Lines (R3) are not rules:
they count crossings in both directions into the history and the daily
summary.

## One alert per episode

Rules never fire per frame. An episode starts when the condition becomes
true (for `crowd`, when it has held for `seconds`), ends when the condition
has been false for `release_seconds` (30), and after an alert the rule is
silent for `cooldown_seconds` (60). A track younger than `debounce_seconds`
(1) is ignored, so a detector flicker on a shadow does not count. The
headcount for `crowd` is the median over `smooth_seconds` (3), so a person
the detector drops for a few frames does not reset the hold timer. The
defaults live under `alerting` in `site.json`; any of them can be set per
rule.

A rule can carry `"schedule": "18:00-07:00"`, a daily window of local time
that may cross midnight. Outside it the rule is off: nothing fires, an
episode still open when the window closes ends without a message, and an
`enter` rule fires at opening time if the object is still there. A replay
applies schedules only when told what time the file starts at:
`cambox replay yard --file ... --clock 19:30`.

## The clip

Every alert becomes one message: a clip of about 5 s (2 s before the
trigger, 3 s after, 720p, the zone and the triggering box drawn on it) and a
caption with the rule text, the camera and the local time.

![R7 clip: the waiting room over the limit](img/alert_waiting.gif)

Clips are kept on disk under `data/clips/<camera>/` for `clips.keep_days`
(7) or `clips.max_gb` (5), whichever comes first, oldest deleted first. The
recorder holds a 2 s ring buffer per camera and encodes with ffmpeg, which
takes about 0.3 s for 50 frames; the delivery timing is in
[performance.md](performance.md).

## Telegram

The notifier owns a queue and one sender thread, so a slow or dead
connection never stalls a camera. A failed send stays at the head of the
queue and is retried after 5, 15 and then every 60 s, oldest first, so
nothing is lost during an outage. If more than `telegram.burst_limit` (10)
messages are waiting when the connection comes back, they are collapsed
into one summary message plus the `telegram.burst_clips` (3) most recent
clips. Every successful delivery is logged with the time since the alert.

Setup: create a bot with `@BotFather`, add it to the group, copy
`.env.example` to `.env` and fill in `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID` (a group id is negative). The box runs without Telegram
when the variables are missing. The quickest check of the bot:

```
uv run cambox replay yard --file data/streams/yard_wait.mkv --telegram
```

sends the R1 and R2 clips of the long gate wait.
