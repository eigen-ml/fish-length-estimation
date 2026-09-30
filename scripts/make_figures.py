#!/usr/bin/env python3
"""Figures for the README: detector predictions on test images and the length measurement."""

import argparse
import random
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fishsize.measure import ellipse_length_px, mask_length_px  # noqa: E402

OUT = ROOT / "docs" / "img"


def predictions(model_path: Path, images_dir: Path, labels_dir: Path, n: int = 6, seed: int = 3) -> None:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    images = sorted(images_dir.glob("*.jpg"))
    random.Random(seed).shuffle(images)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.8))
    for ax, image_path in zip(axes.flat, images[:n]):
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        ax.imshow(image)
        label = labels_dir / (image_path.stem + ".txt")
        for line in label.read_text().splitlines() if label.is_file() else []:
            _, cx, cy, bw, bh = map(float, line.split()[:5])
            ax.add_patch(plt.Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h,
                                       fill=False, ec="white", lw=1.2, ls="--"))
        result = model.predict(image[:, :, ::-1], conf=0.4, verbose=False)[0]
        for (x1, y1, x2, y2), conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ff7f0e", lw=1.8))
            ax.text(x1 + 2, y1 - 3, f"{conf:.2f}", color="#ff7f0e", fontsize=8, weight="bold")
        ax.axis("off")
    fig.suptitle("Test images: detector boxes (orange, confidence) and labelled boxes (white, dashed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "predictions.jpg", dpi=110)
    plt.close(fig)


def measurement() -> None:
    size, length = 520, 360
    x = np.linspace(-0.5, 0.35, 200) * length
    half = 0.12 * length * np.sin(np.pi * (x / length + 0.5) / 0.85) ** 0.8
    outline = np.vstack([np.stack([x, half], 1), np.array([[0.5, 0.12], [0.44, 0.0], [0.5, -0.12]]) * length,
                         np.stack([x[::-1], -half[::-1]], 1)])
    theta = np.radians(28)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts = (outline @ rot.T + size / 2).round().astype(np.int32)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [pts], 1)

    pca = mask_length_px(mask)
    ell = ellipse_length_px(mask)
    ys, xs = np.nonzero(mask)
    centre = np.array([xs.mean(), ys.mean()])
    axis = rot @ np.array([1.0, 0.0])
    proj = (np.stack([xs, ys], 1) - centre) @ axis
    p0, p1 = centre + axis * proj.min(), centre + axis * proj.max()

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(mask, cmap="Blues", vmin=0, vmax=1.6)
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#d62728", lw=2)
    ax.text(0.03, 0.95, f"true length   {length} px\nprincipal axis {pca:.0f} px\nellipse fit    {ell:.0f} px",
            transform=ax.transAxes, va="top", family="monospace", fontsize=9)
    ax.set_title("Length along the principal axis of the mask", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "measurement.png", dpi=110)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="trained weights for the prediction figure")
    parser.add_argument("--data", type=Path, help="dataset folder from prepare_dataset.py")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    measurement()
    if args.model and args.data:
        predictions(args.model, args.data / "test" / "images", args.data / "test" / "labels")
    print(f"wrote figures to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
