# Health alerts

Three things are watched besides the scenes themselves. Thresholds live
under `health` in `site.json`; the brief's wording is in
[requirements.md](requirements.md), section 6.

## Camera offline

No new frame for `offline_after_seconds` (60): "Camera yard is offline since
17:48:51" with the time of the last frame; a reminder at most once an hour
while it lasts; "back online (offline for 7 min)" when frames resume.
Offline minutes per camera also go into the daily summary. On the stand,
unplugging a stream is reported after 63 s and the return 3 s after the
stream is back.

## Camera view changed

![The alert picture: reference frame on the left, the camera now on the right](img/view_changed.jpg)

Every `view_every_seconds` (30) the current frame is compared with the
reference frame the zones were drawn on. ORB key points of the reference
(inside the camera's `landmarks` polygons if any were drawn, otherwise the
whole frame) are matched in the current frame and a homography is fitted
with RANSAC. The decision is about geometry, never about how similar the
pictures look:

| finding | meaning | threshold |
|---|---|---|
| fewer agreeing points than `view_min_inliers` | the scene is not recognisable: lens covered, blinded, pointed at a wall | 15 |
| the image centre moved more than `view_max_shift_px` | camera knocked or turned | 40 px |
| rotation above `view_max_rotation_deg` | camera turned about its axis | 2 degrees |
| scale change above `view_max_scale` | zoom changed | 5 % |
| sharpness below `view_min_sharpness` of the camera's own recent frames, daylight only | lens smeared or out of focus | 0.3 |

Two checks in a row switch the state, so a truck passing in front of the
lens does not alert. The alert carries the reference and the current frame
side by side and tells the officer what to do: if the camera was knocked,
return it to its home position (the preset on the camera or the NVR); the
rules resume on their own once the view matches again. If the new position
is wanted, redraw the zones on the new view (`tools/zone_editor.py <camera>
--grab`, which also stores the new reference frame) and restart the
service. The rules of that camera stay paused while the view is changed,
because the zones no longer mean what they meant.

Why landmarks and geometry rather than image similarity: a real camera sees
snow, leaves, night, headlights and parked cars come and go, and all of it
changes the picture without moving the camera. Measured on the stand: the
re-aimed `yard_smoker` clip gives 300 agreeing points but a 230 px shift and
a 5 % zoom change; the same parking lot on another day, in other light and
with other cars, still gives 80 to 130 points and a shift under 9 px;
synthetic tests on the yard reference with gamma 0.5 and 2.2, a quarter of
the brightness, half the frame in shadow, "snow" on the ground and sensor
noise all keep 700 to 1600 points and a shift of 0 px, while 20 px of shift,
3 degrees of rotation, 8 % of zoom, a blurred lens and a covered lens are
each caught by their own criterion. Where a scene has little fixed
structure, the installer marks the parts of the frame to use with
`--landmark` in the zone editor.

## Restart

After a restart the box sends one message with when the previous run
started and when it was last seen alive, from the `runs` table of the
history, so a crash loop or a power cut is visible in the group.
