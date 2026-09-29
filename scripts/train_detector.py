#!/usr/bin/env python3
"""Train a YOLO fish detector with Ultralytics (pip install ".[detect]")."""

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="data.yaml from prepare_dataset.py")
    parser.add_argument("--model", default="yolov8n.pt", help="starting weights, e.g. yolov8n.pt or yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="'cpu', '0' for the first GPU, ...")
    parser.add_argument("--name", default="fish")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, name=args.name, seed=0, deterministic=True)
    metrics = model.val(data=str(args.data), split="test", imgsz=args.imgsz, device=args.device)
    print(f"test mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
