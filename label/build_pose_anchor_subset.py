#!/usr/bin/env python
"""Select single-person COCO images from one real split as generation anchors.

Anchors provide the edge (canny) control for image-guided generation, so they must come
from the real *training* split only; anchor-val and held-out test images never reach the
generator.

Config:

    pose_anchor_subset:
      annotation_json: artifacts/datasets/coco_val2017/annotations/person_keypoints_val2017.json
      images_dir: artifacts/datasets/coco_val2017/val2017
      split_ids: .../label/real_split_ids.json   # written by coco_to_yolo_pose
      split: train
      min_visible_keypoints: 12
      min_area_ratio: 0.05       # person bbox area / image area
      output_name: anchor_subset

Output: <run_dir>/label/<output_name>/images/*.jpg and
labels/pose_annotations_single_person_subset.json (COCO subset), plus report.json.
An image qualifies when it has exactly one person annotation, no crowd annotation, at
least ``min_visible_keypoints`` labelled keypoints, and a large enough person box.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config_io import load_config, resolve_run_dir
from common.manifest_io import read_json, write_json

LABEL_FILE_NAME = "pose_annotations_single_person_subset.json"


def visible_keypoints(ann: Mapping[str, Any]) -> int:
    kps = ann.get("keypoints") or []
    return sum(1 for i in range(2, len(kps), 3) if kps[i] > 0)


def select_single_person_images(
    data: Mapping[str, Any],
    *,
    allowed_ids: set[int],
    min_visible_keypoints: int,
    min_area_ratio: float,
) -> Tuple[List[int], Dict[str, int]]:
    images = {img["id"]: img for img in data["images"]}
    persons: Dict[int, List[Mapping[str, Any]]] = {}
    crowd: set[int] = set()
    for ann in data["annotations"]:
        if ann.get("category_id", 1) != 1:
            continue
        if ann.get("iscrowd", 0):
            crowd.add(ann["image_id"])
            continue
        persons.setdefault(ann["image_id"], []).append(ann)

    counts = {"split_images": 0, "multi_person": 0, "crowd": 0, "few_keypoints": 0, "small_person": 0}
    selected: List[int] = []
    for image_id in sorted(allowed_ids):
        if image_id not in images or image_id not in persons:
            continue
        counts["split_images"] += 1
        if image_id in crowd:
            counts["crowd"] += 1
            continue
        anns = persons[image_id]
        if len(anns) != 1:
            counts["multi_person"] += 1
            continue
        ann = anns[0]
        if visible_keypoints(ann) < min_visible_keypoints:
            counts["few_keypoints"] += 1
            continue
        meta = images[image_id]
        area_ratio = (ann["bbox"][2] * ann["bbox"][3]) / float(meta["width"] * meta["height"])
        if area_ratio < min_area_ratio:
            counts["small_person"] += 1
            continue
        selected.append(image_id)
    counts["selected"] = len(selected)
    return selected, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a single-person anchor subset from a real split")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    run_dir = resolve_run_dir(config)
    cfg: Dict[str, Any] = config.get("pose_anchor_subset", {})

    ann_json = Path(str(cfg["annotation_json"]))
    images_dir = Path(str(cfg["images_dir"]))
    split_ids_path = Path(str(cfg["split_ids"]))
    split = str(cfg.get("split", "train"))
    output_name = str(cfg.get("output_name", "anchor_subset")).strip() or "anchor_subset"

    split_ids = read_json(split_ids_path)
    if split not in split_ids:
        raise ValueError(f"split {split!r} not in {split_ids_path}; available: {sorted(split_ids)}")
    data = json.loads(ann_json.read_text(encoding="utf-8"))
    selected, counts = select_single_person_images(
        data,
        allowed_ids={int(i) for i in split_ids[split]},
        min_visible_keypoints=int(cfg.get("min_visible_keypoints", 12)),
        min_area_ratio=float(cfg.get("min_area_ratio", 0.05)),
    )
    if not selected:
        raise RuntimeError("no anchor images matched the criteria")

    out_dir = run_dir / "label" / output_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir(parents=True)
    keep = set(selected)
    subset_images = [img for img in data["images"] if img["id"] in keep]
    for img in subset_images:
        shutil.copy2(images_dir / img["file_name"], out_dir / "images" / img["file_name"])
    subset = {
        "images": subset_images,
        "annotations": [a for a in data["annotations"] if a["image_id"] in keep],
        "categories": data.get("categories", [{"id": 1, "name": "person"}]),
    }
    (out_dir / "labels" / LABEL_FILE_NAME).write_text(json.dumps(subset), encoding="utf-8")

    report = {
        "stage": "pose_anchor_subset",
        "annotation_json": str(ann_json),
        "split_ids": str(split_ids_path),
        "split": split,
        "min_visible_keypoints": int(cfg.get("min_visible_keypoints", 12)),
        "min_area_ratio": float(cfg.get("min_area_ratio", 0.05)),
        "counts": counts,
        "image_ids": selected,
        "out_dir": str(out_dir),
    }
    write_json(out_dir / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "image_ids"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
