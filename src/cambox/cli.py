"""Command line entry point: `cambox run`, `cambox check`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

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

    p_run = sub.add_parser("run", help="process the cameras from site.json")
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

    args = parser.parse_args(argv)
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
            print(f"  {cam.id:<12} {cam.rtsp_url}  zones: {len(cam.zones)}")
        return 0

    debug = app.DebugOptions(
        stream=args.debug,
        write=args.debug_write,
        rtsp_base=args.debug_url,
        out_dir=args.debug_dir,
    )
    return app.run(site, args.camera, debug, fps=args.fps)


if __name__ == "__main__":
    sys.exit(main())
