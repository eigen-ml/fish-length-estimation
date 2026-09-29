#!/usr/bin/env python3
"""Detect fish in an image or video and write length / weight estimates to CSV.

The scale must be given, either directly (--cm-per-px) or from a reference
object measured in the image (--ref-px with --ref-cm). With a segmentation
model the length comes from the mask; with a detection model it falls back
to the longer side of the box, which is only right for fish parallel to the
image axes.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishsize.measure import box_length_px, mask_length_px, scale_cm_per_px, weight_from_length  # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def frames(path: Path, every: int):
    if path.suffix.lower() in VIDEO_SUFFIXES:
        capture = cv2.VideoCapture(str(path))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                yield index, frame
            index += 1
        capture.release()
    else:
        frame = cv2.imread(str(path))
        if frame is None:
            raise SystemExit(f"could not read {path}")
        yield 0, frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", required=True, help="trained YOLO weights (.pt)")
    scale = parser.add_mutually_exclusive_group(required=True)
    scale.add_argument("--cm-per-px", type=float)
    scale.add_argument("--ref-px", type=float, help="length of the reference object in pixels")
    parser.add_argument("--ref-cm", type=float, help="real length of the reference object in cm")
    parser.add_argument("--a", type=float, default=0.01, help="W = a L^b, default a=0.01")
    parser.add_argument("--b", type=float, default=3.0, help="W = a L^b, default b=3")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--every", type=int, default=10, help="video: use every Nth frame")
    parser.add_argument("--out", type=Path, default=Path("measurements.csv"))
    args = parser.parse_args()

    if args.ref_px is not None:
        if args.ref_cm is None:
            parser.error("--ref-px needs --ref-cm")
        cm_per_px = scale_cm_per_px(args.ref_px, args.ref_cm)
    else:
        cm_per_px = args.cm_per_px

    from ultralytics import YOLO

    model = YOLO(args.model)
    rows = []
    for index, frame in frames(args.source, args.every):
        result = model.predict(frame, conf=args.conf, verbose=False)[0]
        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        for i, box in enumerate(result.boxes.xywh.cpu().numpy()):
            if masks is not None:
                mask = cv2.resize(masks[i].astype(np.uint8), (frame.shape[1], frame.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
                length_px, method = mask_length_px(mask), "mask"
            else:
                length_px, method = box_length_px(box[2], box[3]), "box"
            if not length_px:
                continue
            length_cm = length_px * cm_per_px
            rows.append({
                "frame": index,
                "detection": i,
                "confidence": round(float(result.boxes.conf[i]), 3),
                "method": method,
                "length_px": round(length_px, 1),
                "length_cm": round(length_cm, 2),
                "weight_g": round(weight_from_length(length_cm, args.a, args.b), 1),
            })

    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame", "detection", "confidence", "method",
                                                    "length_px", "length_cm", "weight_g"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} detections written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
