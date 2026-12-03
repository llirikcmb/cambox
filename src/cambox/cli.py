"""Command line entry point: `cambox check | run | replay | export | summary`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from cambox import app, config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cambox", description="Zone-based alerts from RTSP cameras."
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="debug-level logging"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="validate site.json and list the cameras")
    p_check.add_argument(
        "--site", default="configs/site.json", help="path to site.json"
    )

    p_run = sub.add_parser("run", help="process the live cameras from site.json")
    p_run.add_argument("--site", default="configs/site.json", help="path to site.json")
    p_run.add_argument(
        "--camera", action="append", metavar="ID", help="only this camera (repeatable)"
    )
    p_run.add_argument(
        "--fps", type=float, help="override processing_fps from site.json"
    )
    p_run.add_argument(
        "--debug",
        action="store_true",
        help="publish the annotated video to MediaMTX as debug/<camera>",
    )
    p_run.add_argument(
        "--debug-write",
        action="store_true",
        help="record the annotated video to data/debug/<camera>_<time>.mp4",
    )
    p_run.add_argument(
        "--debug-url",
        default="rtsp://localhost:8554/debug",
        help="base RTSP URL for --debug (default: %(default)s)",
    )
    p_run.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("data/debug"),
        help="directory for --debug-write (default: %(default)s)",
    )
    p_run.add_argument(
        "--events",
        type=Path,
        metavar="FILE",
        help="append crossings, stays and alerts to this JSONL file",
    )
    p_run.add_argument(
        "--no-telegram",
        action="store_true",
        help="write clips but do not send them even if the bot is configured",
    )
    p_run.add_argument(
        "--mem-log",
        type=Path,
        metavar="FILE",
        help="append a memory breakdown (kernel, glibc malloc, Python tracemalloc) "
        "to this JSON-lines file every --mem-every seconds and on SIGUSR1; "
        "for the soak test, costs a few percent of CPU",
    )
    p_run.add_argument(
        "--mem-every",
        type=float,
        default=3600.0,
        metavar="SEC",
        help="interval of --mem-log records (default: %(default)s)",
    )

    p_rep = sub.add_parser(
        "replay",
        help="process a video file as one camera, repeatably and faster than real time",
        description="Process a video file through the same pipeline as a live camera, "
        "with time taken from the file. Prints a summary of crossings and stays.",
    )
    p_rep.add_argument(
        "camera", help="camera id from site.json whose zones and lines apply"
    )
    p_rep.add_argument(
        "--file", type=Path, help="video file (default: data/streams/<camera>.mkv)"
    )
    p_rep.add_argument("--site", default="configs/site.json", help="path to site.json")
    p_rep.add_argument(
        "--fps",
        type=float,
        help="processing rate (default: processing_fps from site.json)",
    )
    p_rep.add_argument(
        "--model", help="override detector.model, e.g. models/yolo11s.pt"
    )
    p_rep.add_argument(
        "--imgsz", type=int, help="override the detector input size for this camera"
    )
    p_rep.add_argument(
        "--debug-write",
        action="store_true",
        help="write the annotated video to data/debug/<camera>_<file>_replay.mp4",
    )
    p_rep.add_argument("--debug-dir", type=Path, default=Path("data/debug"))
    p_rep.add_argument(
        "--clock",
        metavar="HH:MM",
        type=config.parse_hhmm,
        help="local time the file starts at; needed for rules with a schedule",
    )
    p_rep.add_argument(
        "--events",
        type=Path,
        metavar="FILE",
        help="write crossings, stays and alerts to this JSONL file",
    )
    p_rep.add_argument(
        "--telegram",
        action="store_true",
        help="send the alert clips to the configured Telegram group",
    )

    p_exp = sub.add_parser(
        "export",
        help="build TensorRT FP16 engines for every input size used in site.json",
    )
    p_exp.add_argument("--site", default="configs/site.json", help="path to site.json")
    p_exp.add_argument(
        "--imgsz",
        type=int,
        nargs="*",
        help="sizes to build instead of those in site.json",
    )
    p_exp.add_argument("--force", action="store_true", help="rebuild existing engines")

    p_sum = sub.add_parser(
        "summary",
        help="print (or send) the daily summary for a day from the SQLite history",
    )
    p_sum.add_argument("--site", default="configs/site.json", help="path to site.json")
    p_sum.add_argument(
        "--date",
        help="day as YYYY-MM-DD (default: yesterday)",
    )
    p_sum.add_argument(
        "--db", type=Path, help="SQLite file (default: db from site.json)"
    )
    p_sum.add_argument(
        "--send", action="store_true", help="also send it to the Telegram group"
    )

    args = parser.parse_args(argv)
    load_dotenv()  # TELEGRAM_* from ./.env, if present; never overrides the environment
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        site = config.load(args.site)
    except FileNotFoundError:
        print(f"site config not found: {args.site}", file=sys.stderr)
        return 2
    except ValidationError as e:
        print(f"invalid site config {args.site}:\n{e}", file=sys.stderr)
        return 2

    if args.command == "check":
        print(
            f"{site.site_name}: {len(site.cameras)} camera(s), processing at {site.processing_fps:g} fps"
        )
        for cam in site.cameras:
            shapes = (
                ", ".join([z.name for z in cam.zones] + [ln.name for ln in cam.lines])
                or "-"
            )
            print(f"  {cam.id:<12} {cam.rtsp_url}  shapes: {shapes}")
        return 0

    if args.command == "export":
        import cv2

        from cambox.detect.yolo import export_engine, input_shape

        shapes = set()
        sizes = args.imgsz or sorted(
            {c.imgsz or site.detector.imgsz for c in site.cameras}
        )
        for cam in site.cameras:
            hw = None
            if cam.reference_frame:
                ref = cv2.imread(cam.reference_frame)
                hw = ref.shape[:2] if ref is not None else None
            for size in sizes if args.imgsz else [cam.imgsz or site.detector.imgsz]:
                shapes.add(input_shape(size, hw))
        models = [site.detector.model]
        if any(z.facing_camera for c in site.cameras for z in c.zones):
            models.append(site.detector.pose_model)
        for model in models:
            for shape in sorted(shapes):
                print(f"{model} for input {shape[0]}x{shape[1]}: ", end="", flush=True)
                print(export_engine(model, shape, args.force))
        return 0

    if args.command == "summary":
        from datetime import date, timedelta

        from cambox.notify import TelegramNotifier
        from cambox.report import build_report
        from cambox.store import Store

        day = (
            date.fromisoformat(args.date)
            if args.date
            else date.today() - timedelta(days=1)
        )
        text = build_report(Store(args.db or site.db), day, site)
        print(text)
        if args.send:
            notifier = TelegramNotifier.from_env(site.telegram)
            if notifier is None:
                return 2
            notifier.send(text)
            notifier.close()
        return 0

    if args.command == "replay":
        try:
            camera = site.camera(args.camera)
        except KeyError:
            print(f"no camera '{args.camera}' in {args.site}", file=sys.stderr)
            return 2
        if args.model:
            site.detector.model = args.model
        if args.imgsz:
            camera.imgsz = args.imgsz
        path = args.file or Path("data/streams") / f"{args.camera}.mkv"
        if not path.exists():
            print(f"video not found: {path}", file=sys.stderr)
            return 2
        return app.replay(
            site,
            args.camera,
            path,
            args.fps,
            args.debug_write,
            args.debug_dir,
            args.events,
            telegram=args.telegram,
            clock=args.clock,
        )

    debug = app.DebugOptions(
        stream=args.debug,
        write=args.debug_write,
        rtsp_base=args.debug_url,
        out_dir=args.debug_dir,
    )
    return app.run(
        site,
        args.camera,
        debug,
        fps=args.fps,
        events_path=args.events,
        telegram=not args.no_telegram,
        mem_log=args.mem_log,
        mem_every=args.mem_every,
    )


if __name__ == "__main__":
    sys.exit(main())
