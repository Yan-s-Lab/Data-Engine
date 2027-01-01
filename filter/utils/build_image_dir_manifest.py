#!/usr/bin/env python
"""Write a JSONL manifest (sample_id, image_path) for every image in a directory.

Used to score real images with the same filters as synthetic ones, e.g. to calibrate
acceptance thresholds on the real training split:

    python filter/utils/build_image_dir_manifest.py \
        --image-dir .../real_train_anchor/images/train --out .../real_train_images.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.manifest_io import write_jsonl

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Manifest of all images in a directory")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    images = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise FileNotFoundError(f"no images in {args.image_dir}")
    write_jsonl(args.out, [{"sample_id": p.stem, "image_path": str(p.resolve())} for p in images])
    print(json.dumps({"image_dir": str(args.image_dir), "images": len(images), "out": str(args.out)}))


if __name__ == "__main__":
    main()
