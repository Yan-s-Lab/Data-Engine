#!/usr/bin/env python
"""Train YOLO11-pose model. Wrapper around ultralytics YOLO.train() for pose task."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config_io import load_config, resolve_run_dir
from common.manifest_io import write_json


def ensure_ultralytics() -> Any:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pip install ultralytics") from exc
    return YOLO


def _load_dataset_yaml(dataset_yaml: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pip install pyyaml") from exc
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"dataset yaml root must be a mapping: {dataset_yaml}")
    return data


def _resolve_dataset_dir(base_root: Path, relative_value: str) -> Path:
    path = Path(relative_value)
    if path.is_absolute():
        return path
    return base_root / path


def summarize_dataset_sources(dataset_yaml: Path) -> Dict[str, int]:
    data = _load_dataset_yaml(dataset_yaml)
    root = _resolve_dataset_dir(dataset_yaml.parent, str(data.get("path", dataset_yaml.parent)))
    train_rel = str(data.get("train", "images/train"))
    val_rel = str(data.get("val", "images/val"))
    train_dir = _resolve_dataset_dir(root, train_rel)
    val_dir = _resolve_dataset_dir(root, val_rel)

    train_files = sorted(p for p in train_dir.iterdir() if p.is_file()) if train_dir.exists() else []
    val_files = sorted(p for p in val_dir.iterdir() if p.is_file()) if val_dir.exists() else []

    real_train_images = 0
    real_dup_train_images = 0
    synth_train_images = 0
    for path in train_files:
        name = path.name
        if name.startswith("real_"):
            real_train_images += 1
        elif name.startswith("realdup_"):
            real_dup_train_images += 1
        elif name.startswith("synth_"):
            synth_train_images += 1

    if real_train_images == 0 and real_dup_train_images == 0 and synth_train_images == 0:
        dataset_root_str = str(root)
        if "real_train_anchor" in dataset_root_str or "real_dataset" in dataset_root_str:
            real_train_images = len(train_files)
        else:
            synth_train_images = len(train_files)

    return {
        "train_images": len(train_files),
        "val_images": len(val_files),
        "real_train_images": real_train_images,
        "real_dup_train_images": real_dup_train_images,
        "synth_train_images": synth_train_images,
    }


def count_completed_epochs(save_dir: Path, *, fallback: int) -> int:
    """Count epochs actually run from ultralytics results.csv (early stopping can end sooner)."""
    results_csv = save_dir / "results.csv"
    if not results_csv.exists():
        return fallback
    lines = [line for line in results_csv.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(0, len(lines) - 1)


def estimate_update_counts(
    *,
    train_images: int,
    batch: int,
    epochs_completed: int,
    nominal_batch_size: int = 64,
) -> Dict[str, int]:
    """Count training iterations (batches) and estimate optimizer steps for one run.

    ``train_iterations`` is exact when the run is not stopped early. Ultralytics
    accumulates gradients up to a nominal batch size (``nbs``, default 64) and uses
    smaller accumulation during warmup, so ``optimizer_steps`` is an approximation.
    """
    batches_per_epoch = math.ceil(train_images / batch) if batch > 0 else 0
    iterations = batches_per_epoch * epochs_completed
    accumulate = max(round(nominal_batch_size / batch), 1) if batch > 0 else 1
    return {
        "batches_per_epoch": batches_per_epoch,
        "epochs_completed": epochs_completed,
        "train_iterations": iterations,
        "gradient_accumulation": accumulate,
        "optimizer_steps": iterations // accumulate,
    }


def build_model(YOLO: Any, *, model_name: str, init_weights: str | None) -> Any:
    """Build the pose model; optionally transfer weights from another checkpoint.

    ``model: yolo11s-pose.pt`` fine-tunes the COCO-pose-pretrained model.
    ``model: yolo11s-pose.yaml`` + ``init_weights: yolo11s-cls.pt`` builds the pose
    architecture and transfers only the ImageNet-pretrained backbone.
    """
    model = YOLO(model_name)
    if init_weights:
        model = model.load(init_weights)
    return model


def build_train_kwargs(
    train_cfg: Mapping[str, Any],
    *,
    dataset_yaml: Path,
    train_dir: Path,
) -> Dict[str, Any]:
    epochs = int(train_cfg.get("epochs", 100))
    kwargs: Dict[str, Any] = {
        "data": str(dataset_yaml),
        "epochs": epochs,
        "imgsz": int(train_cfg.get("imgsz", 640)),
        "batch": int(train_cfg.get("batch", 16)),
        "device": str(train_cfg.get("device", "0")),
        "workers": int(train_cfg.get("workers", 4)),
        "patience": int(train_cfg.get("patience", 30)),
        "seed": int(train_cfg.get("seed", 0)),
        "deterministic": bool(train_cfg.get("deterministic", True)),
        # Absolute: recent Ultralytics nests a relative project under runs/<task>/.
        "project": str(train_dir.resolve()),
        "name": "exp",
        "exist_ok": True,
    }
    extra_args = train_cfg.get("extra_args", {}) or {}
    if not isinstance(extra_args, Mapping):
        raise ValueError("train_yolo.extra_args must be a mapping")
    reserved = {"data", "project", "name", "exist_ok"}
    clashes = reserved.intersection(extra_args)
    if clashes:
        raise ValueError(f"train_yolo.extra_args must not override: {sorted(clashes)}")
    kwargs.update(dict(extra_args))
    return kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 pose model")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    run_dir = resolve_run_dir(config)
    train_cfg: Dict[str, Any] = config.get("train_yolo", {})

    dataset_yaml = Path(str(train_cfg.get("dataset_yaml", "")))
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"dataset_yaml not found: {dataset_yaml}")
    dataset_summary = summarize_dataset_sources(dataset_yaml)

    YOLO = ensure_ultralytics()
    model_name = str(train_cfg.get("model", "yolo11n-pose.pt"))
    init_weights_raw = train_cfg.get("init_weights")
    init_weights = str(init_weights_raw) if init_weights_raw else None

    train_dir = run_dir / "train_yolo_pose"
    train_dir.mkdir(parents=True, exist_ok=True)
    train_kwargs = build_train_kwargs(train_cfg, dataset_yaml=dataset_yaml, train_dir=train_dir)

    model = build_model(YOLO, model_name=model_name, init_weights=init_weights)
    result = model.train(**train_kwargs)

    metrics = getattr(result, "results_dict", {})
    save_dir = Path(str(getattr(result, "save_dir", train_dir / "exp")))
    best_ckpt = save_dir / "weights" / "best.pt"
    last_ckpt = save_dir / "weights" / "last.pt"
    epochs = int(train_kwargs["epochs"])
    updates = estimate_update_counts(
        train_images=dataset_summary["train_images"],
        batch=int(train_kwargs["batch"]),
        epochs_completed=count_completed_epochs(save_dir, fallback=epochs),
        nominal_batch_size=int(train_kwargs.get("nbs", 64)),
    )

    report = {
        "stage": "train_yolo_pose",
        "run_dir": str(run_dir),
        "dataset_yaml": str(dataset_yaml),
        "dataset_summary": dataset_summary,
        "model": model_name,
        "init_weights": init_weights,
        "epochs": epochs,
        "imgsz": train_kwargs["imgsz"],
        "batch": train_kwargs["batch"],
        "device": train_kwargs["device"],
        "patience": train_kwargs["patience"],
        "seed": train_kwargs["seed"],
        "deterministic": train_kwargs["deterministic"],
        "extra_args": dict(train_cfg.get("extra_args", {}) or {}),
        "updates": updates,
        "save_dir": str(save_dir),
        "best_ckpt": str(best_ckpt),
        "last_ckpt": str(last_ckpt),
        "metrics": metrics,
    }
    write_json(train_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
