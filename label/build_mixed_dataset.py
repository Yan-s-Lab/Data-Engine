#!/usr/bin/env python
"""Build mixed YOLO-pose datasets under a shared real evaluation holdout.

Protocol mode (``shared_eval_dataset`` set) builds one training set per condition:

    build_mixed:
      output_name: train_set
      real_train_dataset: .../real_train_anchor      # images/{train,val}, labels/{train,val}
      shared_eval_dataset: .../real_test_holdout     # images/test (or val)
      checkpoint_val: anchor     # anchor: val=real anchor-val, test=holdout
                                 # holdout (legacy): val=test=holdout
      seed: 0                    # controls every subsample below
      real_count: 300            # optional: subsample real train images ("all" = every one)
      synth_train_dataset: ...   # optional synthetic dataset root
      synth_splits: [train]      # splits of synth_train_dataset to use
      synth_manifest: ...jsonl   # optional instead: rows with image_path + label_path
      synth_count: 120           # optional: subsample synthetic images
      extra_train_slots: 479     # optional: train = real + this many extra slots,
                                 # filled with synth first, then duplicated real images
      link_mode: copy            # copy | hardlink | symlink

Real images are written as ``real_*``, duplicated real images as ``realdup_<k>_*`` and
synthetic images as ``synth_*`` so training reports can count each source.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config_io import load_config, resolve_run_dir
from common.manifest_io import read_jsonl, write_json
from common.real_subset import Sample, list_split_samples, subsample

COCO_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
COCO_KPT_SHAPE = [17, 3]
LINK_MODES = {"copy", "hardlink", "symlink"}
CHECKPOINT_VAL_MODES = {"anchor", "holdout"}



def copy_split(
    src_root: Path,
    dst_root: Path,
    *,
    src_split: str,
    dst_split: str,
    prefix: str | None,
) -> int:
    """Copy images + labels from src split into dst split, prefixing filenames."""
    copied = 0
    for kind in ["images", "labels"]:
        src_dir = src_root / kind / src_split
        dst_dir = dst_root / kind / dst_split
        dst_dir.mkdir(parents=True, exist_ok=True)
        if not src_dir.exists():
            continue
        for f in src_dir.iterdir():
            dst_name = f"{prefix}_{f.name}" if prefix else f.name
            dst = dst_dir / dst_name
            shutil.copy2(f, dst)
            copied += 1
    return copied // 2  # images + labels counted together


def detect_eval_split(dataset_root: Path) -> str:
    for split in ("test", "val"):
        if (dataset_root / "images" / split).exists():
            return split
    raise FileNotFoundError(
        f"shared eval dataset must contain images/test or images/val: {dataset_root}"
    )


def write_dataset_yaml(root: Path, *, val_split: str, test_split: str) -> None:
    import yaml  # type: ignore

    dataset_yaml: Dict[str, Any] = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": f"images/{val_split}",
        "test": f"images/{test_split}",
        "kpt_shape": COCO_KPT_SHAPE,
        "flip_idx": COCO_FLIP_IDX,
        "names": {0: "person"},
    }
    (root / "dataset.yaml").write_text(
        yaml.dump(dataset_yaml, default_flow_style=False, allow_unicode=True),
        encoding="utf-8",
    )


def load_manifest_samples(manifest_path: Path) -> List[Sample]:
    samples: List[Sample] = []
    for row in read_jsonl(manifest_path):
        image_raw = str(row.get("image_path", "")).strip()
        if not image_raw:
            raise ValueError(f"synth_manifest row missing image_path: {manifest_path}")
        label_raw = str(row.get("label_path", "")).strip()
        samples.append(Sample(image=Path(image_raw), label=Path(label_raw) if label_raw else None))
    return samples


def plan_real_duplicates(real: Sequence[Sample], count: int, *, seed: int) -> List[tuple[int, Sample]]:
    """Pick ``count`` real samples to duplicate, cycling a seeded shuffle of ``real``.

    Returns (round, sample) pairs; round k is used in the ``realdup_<k>_`` prefix so
    repeated duplicates of one image stay unique.
    """
    if count <= 0:
        return []
    if not real:
        raise ValueError("cannot fill extra train slots with real duplicates: no real images")
    order = list(real)
    random.Random(seed).shuffle(order)
    return [(i // len(order), order[i % len(order)]) for i in range(count)]


def place_file(src: Path, dst: Path, *, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link_mode == "symlink":
        dst.symlink_to(src.resolve())
        return
    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # cross-device or unsupported: fall back to a copy
    shutil.copy2(src, dst)


def write_samples(
    samples: Sequence[tuple[str, Sample]],
    out_root: Path,
    *,
    split: str,
    link_mode: str,
) -> List[str]:
    """Write (dst_stem_prefix, sample) pairs into out_root/{images,labels}/split."""
    written: List[str] = []
    seen: set[str] = set()
    for prefix, sample in samples:
        dst_name = f"{prefix}{sample.image.name}"
        if dst_name in seen:
            raise ValueError(f"duplicate output filename in split {split}: {dst_name}")
        seen.add(dst_name)
        place_file(sample.image, out_root / "images" / split / dst_name, link_mode=link_mode)
        if sample.label is not None:
            label_dst = out_root / "labels" / split / f"{Path(dst_name).stem}.txt"
            place_file(sample.label, label_dst, link_mode=link_mode)
        written.append(dst_name)
    (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    return written


def _optional_int(cfg: Mapping[str, Any], key: str) -> int | None:
    """Read an optional count; None or "all" means no limit."""
    value = cfg.get(key)
    if value is None or (isinstance(value, str) and value.strip().lower() == "all"):
        return None
    return int(value)


def resolve_synth_samples(mix_cfg: Mapping[str, Any]) -> tuple[List[Sample], str | None]:
    manifest_raw = mix_cfg.get("synth_manifest")
    if manifest_raw:
        manifest = Path(str(manifest_raw))
        return load_manifest_samples(manifest), str(manifest)

    synth_root_raw = mix_cfg.get("synth_train_dataset", mix_cfg.get("synth_dataset"))
    if synth_root_raw is None:
        return [], None
    synth_root = Path(str(synth_root_raw))
    splits = mix_cfg.get("synth_splits", ["train"])
    if isinstance(splits, str):
        splits = [splits]
    samples: List[Sample] = []
    for split in splits:
        samples.extend(list_split_samples(synth_root, str(split)))
    return samples, str(synth_root)


def build_protocol_dataset(mix_cfg: Mapping[str, Any], out_dir: Path) -> Dict[str, Any]:
    real_root = Path(str(mix_cfg.get("real_train_dataset", mix_cfg.get("real_dataset"))))
    shared_eval_root = Path(str(mix_cfg["shared_eval_dataset"]))
    shared_eval_split = detect_eval_split(shared_eval_root)

    checkpoint_val = str(mix_cfg.get("checkpoint_val", "holdout")).strip().lower()
    if checkpoint_val not in CHECKPOINT_VAL_MODES:
        raise ValueError(f"checkpoint_val must be one of {sorted(CHECKPOINT_VAL_MODES)}")
    link_mode = str(mix_cfg.get("link_mode", "copy")).strip().lower()
    if link_mode not in LINK_MODES:
        raise ValueError(f"link_mode must be one of {sorted(LINK_MODES)}")
    seed = int(mix_cfg.get("seed", 0))

    real = subsample(
        list_split_samples(real_root, "train"),
        _optional_int(mix_cfg, "real_count"),
        seed=seed,
        name="real_count",
    )
    synth_all, synth_source = resolve_synth_samples(mix_cfg)
    synth = subsample(
        synth_all,
        _optional_int(mix_cfg, "synth_count"),
        seed=seed + 1,
        name="synth_count",
    )

    extra_slots = _optional_int(mix_cfg, "extra_train_slots")
    n_dup = 0
    if extra_slots is not None:
        if len(synth) > extra_slots:
            raise ValueError(
                f"{len(synth)} synthetic images exceed extra_train_slots={extra_slots}"
            )
        n_dup = extra_slots - len(synth)
    duplicates = plan_real_duplicates(real, n_dup, seed=seed + 2)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    train_items: List[tuple[str, Sample]] = [("real_", s) for s in real]
    train_items += [("synth_", s) for s in synth]
    train_items += [(f"realdup_{k}_", s) for k, s in duplicates]
    train_files = write_samples(train_items, out_dir, split="train", link_mode=link_mode)

    eval_samples = list_split_samples(shared_eval_root, shared_eval_split)
    if checkpoint_val == "anchor":
        val_samples = list_split_samples(real_root, "val")
        if not val_samples:
            raise FileNotFoundError(f"checkpoint_val: anchor needs images/val in {real_root}")
        val_files = write_samples([("", s) for s in val_samples], out_dir, split="val", link_mode=link_mode)
        test_files = write_samples([("", s) for s in eval_samples], out_dir, split="test", link_mode=link_mode)
        write_dataset_yaml(out_dir, val_split="val", test_split="test")
    else:
        val_files = write_samples([("", s) for s in eval_samples], out_dir, split="val", link_mode=link_mode)
        test_files = val_files
        write_dataset_yaml(out_dir, val_split="val", test_split="val")

    write_json(
        out_dir / "composition.json",
        {
            "train": train_files,
            "val": val_files,
            "test": test_files,
        },
    )
    return {
        "stage": "build_mixed_dataset",
        "real_train_dataset": str(real_root),
        "synth_source": synth_source,
        "shared_eval_dataset": str(shared_eval_root),
        "shared_eval_split": shared_eval_split,
        "checkpoint_val": checkpoint_val,
        "seed": seed,
        "link_mode": link_mode,
        "out_dir": str(out_dir),
        "real_train_images": len(real),
        "synth_train_images": len(synth),
        "real_dup_train_images": len(duplicates),
        "extra_train_slots": extra_slots,
        "checkpoint_val_images": len(val_files),
        "eval_images": len(eval_samples),
        "total_train_images": len(train_files),
    }


def build_legacy_dataset(mix_cfg: Mapping[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Legacy compatibility: merge train+val from both datasets into one mixed dataset."""
    real_root_raw = mix_cfg.get("real_train_dataset", mix_cfg.get("real_dataset"))
    synth_root_raw = mix_cfg.get("synth_train_dataset", mix_cfg.get("synth_dataset"))
    if synth_root_raw is None:
        raise ValueError("legacy build_mixed requires synth_train_dataset")
    real_root = Path(str(real_root_raw))
    synth_root = Path(str(synth_root_raw))

    n_real = n_synth = 0
    for split in ["train", "val"]:
        n_real += copy_split(real_root, out_dir, src_split=split, dst_split=split, prefix="real")
        n_synth += copy_split(synth_root, out_dir, src_split=split, dst_split=split, prefix="synth")

    write_dataset_yaml(out_dir, val_split="val", test_split="val")
    return {
        "stage": "build_mixed_dataset",
        "real_dataset": str(real_root),
        "synth_dataset": str(synth_root),
        "out_dir": str(out_dir),
        "real_images": n_real,
        "synth_images": n_synth,
        "total_images": n_real + n_synth,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge real + synth into mixed YOLO-pose dataset")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    run_dir = resolve_run_dir(config)
    mix_cfg: Dict[str, Any] = config.get("build_mixed", {})

    output_name = str(mix_cfg.get("output_name", "mixed_dataset")).strip() or "mixed_dataset"
    out_dir = run_dir / "label" / output_name

    if mix_cfg.get("real_train_dataset", mix_cfg.get("real_dataset")) is None:
        raise ValueError("build_mixed requires real_train_dataset")

    if mix_cfg.get("shared_eval_dataset") is not None:
        report = build_protocol_dataset(mix_cfg, out_dir)
    else:
        report = build_legacy_dataset(mix_cfg, out_dir)
    write_json(out_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
