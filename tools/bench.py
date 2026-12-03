#!/usr/bin/env python3
"""Detector benchmark: PyTorch FP16 against the TensorRT FP16 engines.

    uv run cambox export                      # build the engines first
    uv run tools/bench.py                     # sizes from site.json, parking clip
    uv run tools/bench.py --imgsz 640 1280 --frames 200 --clip data/streams/yard.mkv

For every input size the same frames go through `model.predict` with the
detector's settings (conf, classes, class-agnostic NMS), once with the .pt
model and once with the engine built for that frame shape. Reported per
variant: median and p95 of the whole call (pre-processing, inference,
post-processing, copy of the boxes), the inference part alone as ultralytics
measures it, detections per frame as a sanity check, and the GPU memory the
process holds afterwards. Prints a Markdown table for docs/performance.md.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cambox import config
from cambox.detect.yolo import engine_path, input_shape


def gpu_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return int(out.splitlines()[0]) if out else 0


def frames_from(clip: Path, n: int) -> list:
    cap = cv2.VideoCapture(str(clip))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * total / n))
        ok, f = cap.read()
        if ok:
            out.append(f)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--site", default="configs/site.json")
    ap.add_argument("--clip", type=Path, default=Path("data/streams/parking.mkv"))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--imgsz", type=int, nargs="*")
    args = ap.parse_args()

    from ultralytics import YOLO

    import cambox.detect.yolo  # noqa: F401  (switches ultralytics telemetry off)

    site = config.load(args.site)
    det = site.detector
    sizes = args.imgsz or sorted({c.imgsz or det.imgsz for c in site.cameras})
    frames = frames_from(args.clip, args.frames)
    if not frames:
        sys.exit(f"no frames in {args.clip}")
    hw = frames[0].shape[:2]
    predict = {
        "conf": det.conf,
        "classes": det.classes,
        "agnostic_nms": True,
        "device": 0,
        "verbose": False,
    }
    base_mem = gpu_used_mib()
    rows = []
    for size in sizes:
        shape = input_shape(size, hw)
        variants = [
            ("PyTorch FP16", YOLO(det.model), {"imgsz": size, "quantize": "fp16"})
        ]
        eng = engine_path(det.model, shape)
        if eng.exists():
            variants.append(
                (
                    "TensorRT FP16",
                    YOLO(str(eng), task="detect"),
                    {"imgsz": list(shape)},
                )
            )
        else:
            print(f"(no engine {eng}, run `cambox export`)", file=sys.stderr)
        for name, model, extra in variants:
            for f in frames[:10]:
                model.predict(f, **predict, **extra)
            totals, infer, dets = [], [], 0
            for f in frames:
                t0 = time.perf_counter()
                r = model.predict(f, **predict, **extra)[0]
                _ = r.boxes.xyxy.cpu().numpy()
                totals.append((time.perf_counter() - t0) * 1000)
                infer.append(r.speed["inference"])
                dets += len(r.boxes)
            totals.sort()
            rows.append(
                (
                    f"{shape[0]}x{shape[1]}",
                    name,
                    statistics.median(totals),
                    totals[int(len(totals) * 0.95)],
                    statistics.median(infer),
                    dets / len(frames),
                    gpu_used_mib() - base_mem,
                )
            )
            del model
    print(
        f"\n{len(frames)} frames of {args.clip.name} ({hw[1]}x{hw[0]}), {det.model}\n"
    )
    print(
        "| input | engine | median ms | p95 ms | inference ms | det/frame | GPU MiB |"
    )
    print("|---|---|---|---|---|---|---|")
    for shape, name, med, p95, inf, d, mem in rows:
        print(
            f"| {shape} | {name} | {med:.1f} | {p95:.1f} | {inf:.1f} | {d:.1f} | {mem} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
