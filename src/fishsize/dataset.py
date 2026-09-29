"""Turn a multi-class YOLO dataset export into a single-class "fish" dataset.

The public Roboflow set used here labels 13 reef-fish families twice under
different names (26 classes). For measuring size the species does not matter,
so every box becomes class 0. That export also contains every image twice
(once per naming scheme, same boxes); with ``dedupe=True`` only the first
copy is kept, matched on the file name before Roboflow's ".rf.<hash>" suffix.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict

import yaml

SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def original_name(filename: str) -> str:
    """'FishDataset12_png.rf.12a2d2.jpg' -> 'FishDataset12_png'."""
    return filename.split(".rf.")[0]


def collapse_to_single_class(
    src: "str | Path", dst: "str | Path", name: str = "fish", dedupe: bool = True
) -> Dict[str, int]:
    """Copy images and rewrite every label line's class id to 0.

    Returns the number of images and boxes written per split. Label lines
    with anything other than 5 values (for example polygons) keep their
    coordinates; only the class id is changed.
    """
    src, dst = Path(src), Path(dst)
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError("%s is not empty" % dst)
    counts: Dict[str, int] = {}
    for split in SPLITS:
        image_dir = src / split / "images"
        if not image_dir.is_dir():
            continue
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        n_images = n_boxes = n_duplicates = 0
        seen = set()
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if dedupe:
                key = original_name(image.name)
                if key in seen:
                    n_duplicates += 1
                    continue
                seen.add(key)
            shutil.copy2(image, dst / split / "images" / image.name)
            label = src / split / "labels" / (image.stem + ".txt")
            lines = []
            if label.is_file():
                for line in label.read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 5:
                        lines.append(" ".join(["0"] + parts[1:]))
            (dst / split / "labels" / (image.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            n_images += 1
            n_boxes += len(lines)
        counts[split + "_images"] = n_images
        counts[split + "_boxes"] = n_boxes
        if dedupe:
            counts[split + "_duplicates_skipped"] = n_duplicates

    config = {"path": str(dst.resolve()), "names": {0: name}}
    for split in SPLITS:
        if (dst / split / "images").is_dir():
            config["val" if split == "valid" else split] = split + "/images"
    (dst / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return counts
