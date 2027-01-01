#!/usr/bin/env python
"""Evaluate a trained YOLO11-pose checkpoint and write metrics report.

Single-target mode (legacy):

    eval_yolo:
      dataset_yaml: .../dataset.yaml
      checkpoint: .../best.pt
      split: val

Multi-target mode, used by pose studies:

    eval_yolo:
      checkpoint: auto            # read from <run_dir>/train_yolo_pose/report.json
      checkpoint_select: last     # last | best (used when checkpoint is auto)
      targets:
        - name: holdout
          dataset_yaml: .../dataset.yaml
          split: test
        - name: ochuman
          dataset_yaml: .../ochuman/dataset.yaml
          split: test
          checkpoint_select: best   # optional per-target override

``checkpoint`` may also be a bare Ultralytics model name such as
``yolo11s-pose.pt`` to evaluate pretrained weights without fine-tuning.

In multi-target mode each target writes ``eval_yolo_pose/<name>.json``; targets whose
file already exists are reused (set ``rerun: true`` to evaluate again), so a target added
to the config later is evaluated without re-running the others. A target marked
``optional: true`` is skipped while its dataset_yaml does not exist yet; once the dataset
appears, re-running the pipeline evaluates just that target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config_io import load_config, resolve_run_dir
from common.manifest_io import read_json, write_json

# Key pose metrics from ultralytics results_dict:
#   metrics/pose(mAP50)    — OKS-based mAP@0.5
#   metrics/pose(mAP50-95) — OKS-based mAP@0.5:0.95
#   metrics/box(mAP50)     — bounding box mAP@0.5
CHECKPOINT_KEYS = {"best": "best_ckpt", "last": "last_ckpt"}


def ensure_ultralytics() -> Any:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pip install ultralytics") from exc
    return YOLO


def is_hub_model_name(value: str) -> bool:
    """True for bare names like ``yolo11s-pose.pt`` that Ultralytics can download."""
    path = Path(value)
    return path.suffix == ".pt" and path.name == value


def resolve_checkpoint(raw: str, *, run_dir: Path, select: str) -> str:
    if raw.strip().lower() != "auto":
        path = Path(raw)
        if path.exists() or is_hub_model_name(raw):
            return raw
        raise FileNotFoundError(f"checkpoint not found: {raw}")

    if select not in CHECKPOINT_KEYS:
        raise ValueError(f"checkpoint_select must be one of {sorted(CHECKPOINT_KEYS)}, got {select}")
    train_report_path = run_dir / "train_yolo_pose" / "report.json"
    if not train_report_path.exists():
        raise FileNotFoundError(f"checkpoint: auto needs a train report: {train_report_path}")
    train_report = read_json(train_report_path)
    ckpt = train_report.get(CHECKPOINT_KEYS[select])
    if not ckpt and select == "last":
        ckpt = str(Path(str(train_report.get("save_dir", ""))) / "weights" / "last.pt")
    if not ckpt or not Path(str(ckpt)).exists():
        raise FileNotFoundError(f"{select} checkpoint not found from train report: {ckpt}")
    return str(ckpt)


def is_optional_target(target: Mapping[str, Any]) -> bool:
    return bool(target.get("optional", False)) and target.get("name") is not None


def resolve_targets(eval_cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    raw_targets = eval_cfg.get("targets")
    if raw_targets is None:
        return [
            {
                "name": None,
                "dataset_yaml": str(eval_cfg.get("dataset_yaml", "")),
                "split": str(eval_cfg.get("split", "val")),
            }
        ]
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("eval_yolo.targets must be a non-empty list")

    targets: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_targets:
        if not isinstance(item, Mapping):
            raise ValueError("each eval_yolo.targets entry must be a mapping")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError("each eval_yolo.targets entry needs a name")
        if name in seen:
            raise ValueError(f"duplicate eval target name: {name}")
        seen.add(name)
        target = dict(item)
        target["name"] = name
        target["dataset_yaml"] = str(item.get("dataset_yaml", ""))
        target["split"] = str(item.get("split", "test"))
        targets.append(target)
    return targets


def build_val_kwargs(
    eval_cfg: Mapping[str, Any],
    *,
    dataset_yaml: str,
    split: str,
    eval_dir: Path,
    run_name: str,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "data": dataset_yaml,
        "split": split,
        # Absolute: recent Ultralytics nests a relative project under runs/<task>/.
        "project": str(eval_dir.resolve()),
        "name": run_name,
        "exist_ok": True,
        "plots": bool(eval_cfg.get("plots", False)),
    }
    for key in ("device", "imgsz", "batch"):
        if eval_cfg.get(key) is not None:
            kwargs[key] = eval_cfg[key]
    return kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO11-pose checkpoint")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    run_dir = resolve_run_dir(config)
    eval_cfg: Dict[str, Any] = config.get("eval_yolo", {})

    default_select = str(eval_cfg.get("checkpoint_select", "best")).strip().lower()
    raw_ckpt = str(eval_cfg.get("checkpoint", ""))
    targets: List[Dict[str, Any]] = []
    skipped_targets: List[str] = []
    for target in resolve_targets(eval_cfg):
        if Path(target["dataset_yaml"]).exists():
            targets.append(target)
        elif is_optional_target(target):
            skipped_targets.append(target["name"])
            print(f"[eval_yolo_pose] skip optional target without dataset: {target['name']}")
        else:
            raise FileNotFoundError(f"dataset_yaml not found: {target['dataset_yaml']}")

    eval_dir = run_dir / "eval_yolo_pose"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rerun = bool(eval_cfg.get("rerun", False))

    YOLO = ensure_ultralytics()
    results: Dict[str, Dict[str, Any]] = {}
    for target in targets:
        existing = eval_dir / f"{target['name']}.json" if target["name"] else None
        if existing is not None and existing.exists() and not rerun:
            cached = read_json(existing)
            cached.pop("stage", None)
            results[target["name"]] = cached
            print(f"[eval_yolo_pose] reuse existing result: {existing}")
            continue
        select = str(target.get("checkpoint_select", default_select)).strip().lower()
        target_raw_ckpt = str(target.get("checkpoint", raw_ckpt))
        ckpt = resolve_checkpoint(target_raw_ckpt, run_dir=run_dir, select=select)
        run_name = target["name"] or "val"
        model = YOLO(ckpt)
        result = model.val(
            **build_val_kwargs(
                eval_cfg,
                dataset_yaml=target["dataset_yaml"],
                split=target["split"],
                eval_dir=eval_dir,
                run_name=run_name,
            )
        )
        target_report = {
            "checkpoint": ckpt,
            "checkpoint_select": select if target_raw_ckpt.strip().lower() == "auto" else None,
            "dataset_yaml": target["dataset_yaml"],
            "split": target["split"],
            "metrics": dict(getattr(result, "results_dict", {})),
        }
        results[run_name] = target_report
        if target["name"]:
            write_json(eval_dir / f"{run_name}.json", {"stage": "eval_yolo_pose", **target_report})

    if len(targets) == 1 and targets[0]["name"] is None:
        report = {"stage": "eval_yolo_pose", "run_dir": str(run_dir), **results["val"]}
    else:
        report = {
            "stage": "eval_yolo_pose",
            "run_dir": str(run_dir),
            "targets": results,
            "skipped_targets": skipped_targets,
        }
    write_json(eval_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
