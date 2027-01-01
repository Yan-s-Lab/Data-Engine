"""Seeded, nested subsampling of YOLO-pose dataset splits.

Shared by dataset composition (build_mixed) and synthetic selection (select_synth), so
both resolve exactly the same real-image subset for a given seed and count.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path | None


def list_split_samples(dataset_root: Path, split: str) -> List[Sample]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    if not image_dir.exists():
        return []
    samples: List[Sample] = []
    for image in sorted(image_dir.iterdir()):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = label_dir / f"{image.stem}.txt"
        samples.append(Sample(image=image, label=label if label.exists() else None))
    return samples


def subsample(samples: Sequence[Sample], count: int | None, *, seed: int, name: str) -> List[Sample]:
    """Seeded subsample without replacement; keeps every sample when count is None.

    Takes a prefix of one seeded shuffle, so for a fixed seed smaller counts are subsets
    of larger ones (e.g. 120 synthetic images are contained in the 240-image draw).
    """
    if count is None:
        return list(samples)
    if count < 0 or count > len(samples):
        raise ValueError(f"{name} must be within [0, {len(samples)}], got {count}")
    order = sorted(samples, key=lambda s: str(s.image))
    random.Random(seed).shuffle(order)
    return sorted(order[:count], key=lambda s: str(s.image))
