#!/usr/bin/env python
"""Select a fixed-size synthetic subset from one scored parent pool (paired curation test).

Config:

    select_synth:
      filter1_scores: .../filter/filter1_scores.jsonl      # SigLIP2 margins, full parent pool
      filter2_scores: .../filter/filter2_scores.jsonl      # pose gate, full parent pool
      annotation_manifest: .../label/ai_annotations_manifest.jsonl  # pseudo-labels, full pool
      strategy: two_stage_gate     # see common/synth_selection.py
      k: two_stage                 # int, or two_stage = size of the two-stage accepted set
      seed: 0
      semantic_threshold: null     # default: threshold recorded in filter1 scores
      output_name: synth_selection
      anchor_scope:                # optional: only anchors inside a real subset
        generation_manifests: .../v2_generation/*/generate/synth_manifest.jsonl   # glob or list
        anchor_manifest: .../dataloader/real_manifest.jsonl                       # anchors -> COCO ids
        real_train_dataset: .../real_train_anchor   # same subset rule as build_mixed
        real_count: 400
        seed: 0

Output: <run_dir>/label/<output_name>/selection.jsonl (image_path + label_path per row,
the format build_mixed accepts as synth_manifest) and report.json with per-stage counts.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config_io import load_config, resolve_run_dir
from common.manifest_io import read_jsonl, write_json, write_jsonl
from common.real_subset import list_split_samples, subsample
from common.synth_selection import (
    STRATEGIES,
    build_anchor_provenance,
    join_candidates,
    resolve_k,
    restrict_to_anchor_scope,
    select_candidates,
)


def selection_output_dir(run_dir: Path, select_cfg: Dict[str, Any]) -> Path:
    output_name = str(select_cfg.get("output_name", "synth_selection")).strip() or "synth_selection"
    return run_dir / "label" / output_name


def _required_path(select_cfg: Dict[str, Any], key: str) -> Path:
    raw = str(select_cfg.get(key, "")).strip()
    if not raw:
        raise ValueError(f"select_synth.{key} is required")
    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(f"select_synth.{key} not found: {path}")
    return path


def _manifest_paths(raw: Any) -> List[Path]:
    items = raw if isinstance(raw, list) else [raw]
    paths: List[Path] = []
    for item in items:
        matches = sorted(glob.glob(str(item)))
        if not matches:
            raise FileNotFoundError(f"select_synth.anchor_scope.generation_manifests matched nothing: {item}")
        paths.extend(Path(m) for m in matches)
    return paths


def scope_anchor_ids(scope: Dict[str, Any]) -> set[int]:
    """COCO ids of the real subset a cell trains on (same rule as build_mixed)."""
    count = scope.get("real_count")
    real = subsample(
        list_split_samples(Path(str(scope["real_train_dataset"])), "train"),
        None if count is None or str(count).lower() == "all" else int(count),
        seed=int(scope.get("seed", 0)),
        name="anchor_scope.real_count",
    )
    return {int(s.image.stem) for s in real}


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired synthetic subset selection")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    run_dir = resolve_run_dir(config)
    select_cfg: Dict[str, Any] = dict(config.get("select_synth", {}))

    strategy = str(select_cfg.get("strategy", "")).strip()
    if strategy not in STRATEGIES:
        raise ValueError(f"select_synth.strategy must be one of {STRATEGIES}, got {strategy!r}")
    seed = int(select_cfg.get("seed", 0))
    threshold_raw = select_cfg.get("semantic_threshold")

    filter1_path = _required_path(select_cfg, "filter1_scores")
    filter2_path = _required_path(select_cfg, "filter2_scores")
    annotation_path = _required_path(select_cfg, "annotation_manifest")

    scope = select_cfg.get("anchor_scope")
    provenance = None
    if scope:
        generation_rows = [r for m in _manifest_paths(scope["generation_manifests"]) for r in read_jsonl(m)]
        provenance = build_anchor_provenance(generation_rows, read_jsonl(Path(str(scope["anchor_manifest"]))))
    candidates, counts = join_candidates(
        read_jsonl(filter1_path),
        read_jsonl(filter2_path),
        read_jsonl(annotation_path),
        semantic_threshold=None if threshold_raw is None else float(threshold_raw),
        provenance=provenance,
    )
    if scope:
        candidates = restrict_to_anchor_scope(candidates, scope_anchor_ids(scope))
        counts["scope_eligible"] = len(candidates)
        counts["scope_prompt_only"] = sum(c.anchor_coco_id is None for c in candidates)
        counts["scope_two_stage_pass"] = sum(c.two_stage_pass for c in candidates)
    k = resolve_k(select_cfg.get("k", "two_stage"), candidates)
    chosen = select_candidates(candidates, strategy=strategy, k=k, seed=seed)

    out_dir = selection_output_dir(run_dir, select_cfg)
    write_jsonl(out_dir / "selection.jsonl", [c.to_row() for c in chosen])
    report = {
        "stage": "select_synth",
        "strategy": strategy,
        "k": k,
        "seed": seed,
        "filter1_scores": str(filter1_path),
        "filter2_scores": str(filter2_path),
        "annotation_manifest": str(annotation_path),
        "counts": counts,
        "selected": len(chosen),
        "selected_semantic_pass": sum(c.semantic_pass for c in chosen),
        "selected_structural_pass": sum(c.structural_pass for c in chosen),
        "selected_two_stage_pass": sum(c.two_stage_pass for c in chosen),
        "selection_manifest": str(out_dir / "selection.jsonl"),
    }
    write_json(out_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
