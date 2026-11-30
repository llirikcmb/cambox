#!/usr/bin/env python
"""Draw zones and lines for a camera and store them in site.json.

Usage (from the repository root, with the camera emulator running):

    uv run tools/zone_editor.py yard --grab               # save the reference frame
    uv run tools/zone_editor.py yard --zone apron         # draw or redraw a polygon
    uv run tools/zone_editor.py parking --line lot_entrance --forward in --backward out
    uv run tools/zone_editor.py yard --landmark facade   # where the view check looks for key points
    uv run tools/zone_editor.py yard                      # just look at what is there
    uv run tools/zone_editor.py yard --delete apron
    uv run tools/zone_editor.py yard --render data/review/yard_zones.jpg   # no window

Mouse and keys in the window:

    left click    add a point (a line takes exactly two)
    right click   remove the last point
    f             flip the direction of a line
    c             clear all points
    Enter / s     save to site.json and exit
    Esc / q       exit without saving

Points are stored in full-frame pixels even though the window is scaled to
fit the screen (the whole frame is always visible; --max-width and
--max-height force a size). The reference frame is saved next to the config
(configs/reference/<camera>.jpg) the first time a camera is edited, or when
--grab is given; later checks for a moved camera compare against it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import tkinter
except ImportError:  # pragma: no cover
    tkinter = None

from cambox import config
from cambox.config import Camera, Landmark, Line, Zone
from cambox.debug import overlay

REFERENCE_DIR = Path("configs/reference")


def grab_frame(camera: Camera) -> np.ndarray:
    cap = cv2.VideoCapture(camera.rtsp_url, cv2.CAP_FFMPEG)
    try:
        for _ in range(30):  # skip the first frames, they can be grey or partial
            ok, frame = cap.read()
            if not ok:
                break
        if not ok:
            sys.exit(f"cannot read a frame from {camera.rtsp_url}")
    finally:
        cap.release()
    return frame


def reference_frame(camera: Camera, grab: bool) -> np.ndarray:
    path = (
        Path(camera.reference_frame)
        if camera.reference_frame
        else REFERENCE_DIR / f"{camera.id}.jpg"
    )
    if grab or not path.exists():
        frame = grab_frame(camera)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        camera.reference_frame = str(path)
        print(f"reference frame saved to {path}")
    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f"cannot read reference frame {path}")
    return frame


def screen_fit() -> tuple[int, int]:
    """Largest window (width, height) that fits on the screen with room for
    the title bar and the OpenCV toolbar; falls back to 1280x720."""
    if tkinter is None:
        return 1280, 720
    try:
        root = tkinter.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return max(640, w - 40), max(360, h - 140)
    except tkinter.TclError:  # no display
        return 1280, 720


class Editor:
    def __init__(
        self,
        frame: np.ndarray,
        camera: Camera,
        kind: str,
        name: str,
        max_size: tuple[int, int],
    ) -> None:
        self.frame = frame
        self.camera = camera
        self.kind = kind  # "zone", "line" or "landmark"
        self.name = name
        h, w = frame.shape[:2]
        self.scale = min(1.0, max_size[0] / w, max_size[1] / h)
        self.points: list[tuple[int, int]] = []
        self.window = f"cambox zones: {camera.id}"

    def load_existing(self) -> None:
        for z in self.camera.zones:
            if z.name == self.name and self.kind == "zone":
                self.points = [tuple(p) for p in z.polygon]
        for ln in self.camera.lines:
            if ln.name == self.name and self.kind == "line":
                self.points = [tuple(ln.a), tuple(ln.b)]
        for lm in self.camera.landmarks:
            if lm.name == self.name and self.kind == "landmark":
                self.points = [tuple(p) for p in lm.polygon]

    def on_mouse(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.kind == "line" and len(self.points) == 2:
                return
            self.points.append((int(x / self.scale), int(y / self.scale)))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()

    def current_shape(self) -> Zone | Line | Landmark | None:
        if self.kind == "zone" and len(self.points) >= 3:
            return Zone(name=self.name, polygon=self.points)
        if self.kind == "landmark" and len(self.points) >= 3:
            return Landmark(name=self.name, polygon=self.points)
        if self.kind == "line" and len(self.points) == 2:
            return Line(name=self.name, a=self.points[0], b=self.points[1])
        return None

    def render(self) -> np.ndarray:
        img = self.frame.copy()
        overlay.draw_shapes(img, self.camera, skip=self.name)
        shape = self.current_shape()
        if isinstance(shape, Zone):
            overlay.draw_zone(img, shape, color=overlay.HIGHLIGHT)
        elif isinstance(shape, Line):
            overlay.draw_line(img, shape, color=overlay.HIGHLIGHT)
        else:
            for p, q in zip(self.points, self.points[1:]):
                cv2.line(img, p, q, overlay.HIGHLIGHT, 2, cv2.LINE_AA)
        for p in self.points:
            cv2.circle(img, p, 6, overlay.HIGHLIGHT, -1, cv2.LINE_AA)
        hint = f"{self.kind} '{self.name}': {len(self.points)} pts   L-click add, R-click undo, f flip, c clear, Enter save, Esc quit"
        cv2.putText(
            img,
            hint,
            (12, img.shape[0] - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            hint,
            (12, img.shape[0] - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if self.scale < 1.0:
            img = cv2.resize(
                img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
            )
        return img

    def run(self) -> bool:
        """Open the window; return True if the user asked to save."""
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window, self.on_mouse)
        while True:
            cv2.imshow(self.window, self.render())
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                return False
            if key in (13, 10, ord("s")):
                return True
            if key == ord("c"):
                self.points.clear()
            if key == ord("f") and len(self.points) == 2:
                self.points.reverse()
            if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                return False


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("camera", help="camera id from site.json")
    ap.add_argument("--site", default="configs/site.json")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--zone", metavar="NAME", help="draw or redraw this polygon")
    what.add_argument("--line", metavar="NAME", help="draw or redraw this line")
    what.add_argument(
        "--landmark",
        metavar="NAME",
        help="draw or redraw a polygon of fixed structure for the view check",
    )
    what.add_argument(
        "--delete", metavar="NAME", help="remove this zone, line or landmark"
    )
    ap.add_argument(
        "--forward",
        default=None,
        help="label for crossings along the arrow (lines), default 'in'",
    )
    ap.add_argument(
        "--backward",
        default=None,
        help="label for crossings against the arrow, default 'out'",
    )
    ap.add_argument(
        "--grab",
        action="store_true",
        help="take a new reference frame from the camera first",
    )
    ap.add_argument(
        "--render",
        metavar="FILE",
        help="write the frame with all shapes to FILE and exit, no window",
    )
    ap.add_argument(
        "--max-width",
        type=int,
        help="window width limit in pixels (default: fit the screen)",
    )
    ap.add_argument(
        "--max-height",
        type=int,
        help="window height limit in pixels (default: fit the screen)",
    )
    args = ap.parse_args()

    site = config.load(args.site)
    try:
        camera = site.camera(args.camera)
    except KeyError:
        sys.exit(
            f"no camera '{args.camera}' in {args.site}; known: {', '.join(c.id for c in site.cameras)}"
        )

    if args.delete:
        before = len(camera.zones) + len(camera.lines) + len(camera.landmarks)
        camera.zones = [z for z in camera.zones if z.name != args.delete]
        camera.lines = [ln for ln in camera.lines if ln.name != args.delete]
        camera.landmarks = [lm for lm in camera.landmarks if lm.name != args.delete]
        if before == len(camera.zones) + len(camera.lines) + len(camera.landmarks):
            sys.exit(f"no zone, line or landmark '{args.delete}' on camera {camera.id}")
        config.save(site, args.site)
        print(f"removed '{args.delete}' from {camera.id}")
        return 0

    frame = reference_frame(camera, args.grab)
    if args.grab:
        config.save(site, args.site)
        if not (args.zone or args.line or args.landmark or args.render):
            return 0

    if args.render:
        img = frame.copy()
        overlay.draw_shapes(img, camera)
        cv2.imwrite(args.render, img)
        print(f"written {args.render}")
        return 0

    fit_w, fit_h = screen_fit()
    max_size = (args.max_width or fit_w, args.max_height or fit_h)

    kind, name = (
        ("zone", args.zone)
        if args.zone
        else ("line", args.line)
        if args.line
        else ("landmark", args.landmark)
        if args.landmark
        else (None, None)
    )
    if kind is None:
        editor = Editor(frame, camera, "zone", "", max_size)
        editor.run()
        return 0

    editor = Editor(frame, camera, kind, name, max_size)
    editor.load_existing()
    if not editor.run():
        print("not saved")
        return 1
    shape = editor.current_shape()
    if shape is None:
        print("not enough points, nothing saved")
        return 1
    # Redrawing keeps everything but the geometry (watch list, labels,
    # timing parameters) from the existing shape of that name.
    if isinstance(shape, Zone):
        old_zone = next((z for z in camera.zones if z.name == name), None)
        if old_zone is not None:
            shape = old_zone.model_copy(update={"polygon": shape.polygon})
        camera.zones = [z for z in camera.zones if z.name != name] + [shape]
    elif isinstance(shape, Landmark):
        camera.landmarks = [lm for lm in camera.landmarks if lm.name != name] + [shape]
    else:
        old_line = next((ln for ln in camera.lines if ln.name == name), None)
        if old_line is not None:
            shape = old_line.model_copy(update={"a": shape.a, "b": shape.b})
        if args.forward:
            shape.forward = args.forward
        if args.backward:
            shape.backward = args.backward
        camera.lines = [ln for ln in camera.lines if ln.name != name] + [shape]
    config.save(site, args.site)
    print(f"saved {kind} '{name}' on {camera.id} to {args.site}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
