#!/usr/bin/env python
"""Summarize a pose study: per-run results, per-condition mean/std/CI, paired differences.

Reads every ``<study_dir>/<cell>/pipeline/study_cell.json`` written by
``pipelines/run_pose_study.py`` together with the cell's train and eval reports.

Outputs in the study directory:
  results.csv   one row per (cell, eval target)
  summary.csv   per (condition, target): n, mean, std, 95% CI for each metric
  paired.csv    per (condition, target): seed-paired difference against the reference
  summary.md    the same tables in markdown

Usage:
    python eval/summarize_pose_study.py --study-dir artifacts/runs/.../pose_revision
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.manifest_io import read_json
from common.study_stats import describe, paired_differences, two_sided_p_value

METRIC_KEYS: Dict[str, Tuple[str, ...]] = {
    "pose_map50": ("metrics/mAP50(P)", "metrics/pose(mAP50)"),
    "pose_map50_95": ("metrics/mAP50-95(P)", "metrics/pose(mAP50-95)"),
    "pose_precision": ("metrics/precision(P)",),
    "pose_recall": ("metrics/recall(P)",),
    "box_map50": ("metrics/mAP50(B)", "metrics/box(mAP50)"),
    "box_map50_95": ("metrics/mAP50-95(B)",),
}
HEADLINE_METRICS = ("pose_map50", "pose_map50_95")


def extract_metrics(raw: Mapping[str, Any]) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for name, keys in METRIC_KEYS.items():
        for key in keys:
            if key in raw:
                metrics[name] = float(raw[key])
                break
    return metrics


def eval_targets(eval_report: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    if "targets" in eval_report:
        return {name: t.get("metrics", {}) for name, t in eval_report["targets"].items()}
    return {"val": eval_report.get("metrics", {})}


def collect_rows(study_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for meta_path in sorted(study_dir.glob("*/pipeline/study_cell.json")):
        meta = read_json(meta_path)
        cell_dir = meta_path.parent.parent
        eval_path = cell_dir / "eval_yolo_pose" / "report.json"
        if not eval_path.exists():
            continue
        train_path = cell_dir / "train_yolo_pose" / "report.json"
        train = read_json(train_path) if train_path.exists() else {}
        summary = train.get("dataset_summary", {})
        updates = train.get("updates", {})
        references = meta.get("references")
        if references is None:  # cells written before multi-reference support
            references = [meta["reference"]] if meta.get("reference") else []
        base = {
            "cell_id": meta["cell_id"],
            "condition": meta["condition"],
            "references": ";".join(references),
            "seed": int(meta["seed"]),
            **{f"var_{k}": v for k, v in (meta.get("variables") or {}).items()},
            "train_images": summary.get("train_images", ""),
            "real_train_images": summary.get("real_train_images", ""),
            "real_dup_train_images": summary.get("real_dup_train_images", ""),
            "synth_train_images": summary.get("synth_train_images", ""),
            "epochs_completed": updates.get("epochs_completed", ""),
            "train_iterations": updates.get("train_iterations", ""),
            "optimizer_steps": updates.get("optimizer_steps", ""),
        }
        for target, raw_metrics in eval_targets(read_json(eval_path)).items():
            rows.append({**base, "target": target, **extract_metrics(raw_metrics)})
    return rows


def summarize(rows: Iterable[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_group: Dict[Tuple[str, str], Dict[int, Mapping[str, Any]]] = defaultdict(dict)
    references: Dict[str, List[str]] = {}
    for row in rows:
        by_group[(row["condition"], row["target"])][int(row["seed"])] = row
        if row.get("references"):
            references[row["condition"]] = str(row["references"]).split(";")

    summary_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    for (condition, target), seeds in sorted(by_group.items()):
        out: Dict[str, Any] = {"condition": condition, "target": target, "n": len(seeds)}
        any_row = next(iter(seeds.values()))
        out["train_images"] = any_row.get("train_images", "")
        out["train_iterations"] = any_row.get("train_iterations", "")
        for metric in METRIC_KEYS:
            values = [float(r[metric]) for r in seeds.values() if metric in r]
            stats = describe(values)
            out[f"{metric}_mean"] = stats["mean"]
            out[f"{metric}_std"] = stats["std"]
            out[f"{metric}_ci95"] = stats["ci95"]
        summary_rows.append(out)

        for reference in references.get(condition, []):
            ref_seeds = by_group.get((reference, target))
            if ref_seeds:
                paired_rows.append(_paired_row(condition, reference, target, seeds, ref_seeds))
    return summary_rows, paired_rows


def _paired_row(
    condition: str,
    reference: str,
    target: str,
    seeds: Mapping[int, Mapping[str, Any]],
    ref_seeds: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    paired: Dict[str, Any] = {"condition": condition, "reference": reference, "target": target}
    for metric in METRIC_KEYS:
        values = {s: float(r[metric]) for s, r in seeds.items() if metric in r}
        ref_values = {s: float(r[metric]) for s, r in ref_seeds.items() if metric in r}
        stats = paired_differences(values, ref_values)
        paired["n_pairs"] = stats["n"]
        paired[f"{metric}_diff"] = stats["mean"]
        paired[f"{metric}_diff_ci95"] = stats["ci95"]
        paired[f"{metric}_positive"] = stats["positive"]
        paired[f"{metric}_p"] = two_sided_p_value(stats["t"], int(stats["n"]) - 1)
    return paired


def write_csv(path: Path, rows: List[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(mean: Any, spread: Any) -> str:
    try:
        mean_f, spread_f = float(mean), float(spread)
    except (TypeError, ValueError):
        return ""
    if spread_f != spread_f:  # NaN: single run
        return f"{mean_f:.3f}"
    return f"{mean_f:.3f} ± {spread_f:.3f}"


def render_markdown(summary_rows: List[Mapping[str, Any]], paired_rows: List[Mapping[str, Any]]) -> str:
    lines = ["# Pose study summary", "", "Mean ± std over seeds.", ""]
    lines.append("| Condition | Target | n | Train imgs | Iterations | Pose mAP@0.5 | Pose mAP@0.5:0.95 | Box mAP@0.5 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in summary_rows:
        lines.append(
            f"| {r['condition']} | {r['target']} | {r['n']} | {r['train_images']} | {r['train_iterations']} | "
            f"{_fmt(r['pose_map50_mean'], r['pose_map50_std'])} | "
            f"{_fmt(r['pose_map50_95_mean'], r['pose_map50_95_std'])} | "
            f"{_fmt(r['box_map50_mean'], r['box_map50_std'])} |"
        )
    if paired_rows:
        lines += ["", "Seed-paired difference vs reference: mean ± 95% CI (seeds with a positive difference / pairs; p from paired t-test).", ""]
        lines.append("| Condition | Reference | Target | Δ pose mAP@0.5 | Δ pose mAP@0.5:0.95 |")
        lines.append("|---|---|---|---|---|")
        for r in paired_rows:
            cells = []
            for metric in HEADLINE_METRICS:
                p = r[f"{metric}_p"]
                p_text = "" if p != p else f", p={p:.3f}"
                cells.append(
                    f"{_fmt(r[f'{metric}_diff'], r[f'{metric}_diff_ci95'])} "
                    f"({r[f'{metric}_positive']}/{r['n_pairs']}{p_text})"
                )
            lines.append(f"| {r['condition']} | {r['reference']} | {r['target']} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def summarize_study(study_dir: Path) -> Dict[str, Any]:
    rows = collect_rows(study_dir)
    summary_rows, paired_rows = summarize(rows)
    write_csv(study_dir / "results.csv", rows)
    write_csv(study_dir / "summary.csv", summary_rows)
    write_csv(study_dir / "paired.csv", paired_rows)
    (study_dir / "summary.md").write_text(render_markdown(summary_rows, paired_rows), encoding="utf-8")
    return {
        "study_dir": str(study_dir),
        "result_rows": len(rows),
        "conditions": len({r["condition"] for r in rows}),
        "summary_md": str(study_dir / "summary.md"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a multi-seed pose study")
    parser.add_argument("--study-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize_study(args.study_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
