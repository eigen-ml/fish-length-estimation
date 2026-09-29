#!/usr/bin/env python3
"""Unpack a Roboflow YOLO export (zip or folder) and collapse all classes to "fish"."""

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishsize.dataset import collapse_to_single_class  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Roboflow YOLOv8 export: .zip file or unpacked folder")
    parser.add_argument("output", type=Path, help="new folder for the single-class dataset")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        src = args.source
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as archive:
                archive.extractall(tmp)
            src = Path(tmp)
        counts = collapse_to_single_class(src, args.output)
    for key, value in counts.items():
        print(f"{key:14s} {value:6d}")
    print(f"wrote {args.output / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
