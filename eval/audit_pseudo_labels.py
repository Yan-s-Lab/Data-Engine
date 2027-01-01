#!/usr/bin/env python
"""Audit YOLO26x-pose pseudo-labels against an independent (non-YOLO) pose estimator.

The structural filter and the pseudo-labeller are the same YOLO model, so curation may
favour images that model already handles well. This stage samples images the structural
gate accepted and rejected, runs RTMPose (rtmlib: YOLOX detector + RTMPose, ONNX) as an
independent reference, and reports per stratum how often the pseudo-labels miss people
and how often keypoints disagree, separately for visible and low-confidence (occluded)
joints.

Config:

    audit_pseudo_labels:
      filter1_scores: .../filter1_scores.jsonl
      filter2_scores: .../filter2_scores.jsonl
      annotation_manifest: .../ai_annotations_manifest.jsonl
      semantic_threshold: 0.9
      per_stratum: 200
      seed: 0
      rtm_mode: balanced          # rtmlib Body mode: lightweight | balanced | performance
      device: cpu

Output: <run_dir>/audit/report.json and records.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config_io import load_config, resolve_run_dir
from common.manifest_io import read_jsonl, write_json, write_jsonl
from common.pose_label_agreement import (
    keypoint_similarities,
    match_by_iou,
    parse_yolo_pose_label,
    summarize_agreement,
)
from common.synth_selection import Candidate, join_candidates


def load_reference_estimator(mode: str, device: str) -> Any:
    try:
        from rtmlib import Body  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pip install rtmlib onnxruntime") from exc
    return Body(mode=mode, backend="onnxruntime", device=device)


def audit_image(body: Any, candidate: Candidate) -> Dict[str, Any]:
    import cv2  # type: ignore

    img = cv2.imread(candidate.image_path)
    if img is None:
        raise FileNotFoundError(candidate.image_path)
    height, width = img.shape[:2]
    labels = parse_yolo_pose_label(Path(candidate.label_path).read_text(encoding="utf-8"), width, height)

    ref_boxes = [list(map(float, b[:4])) for b in body.det_model(img)]
    ref_kpts, ref_scores = body.pose_model(img, bboxes=ref_boxes) if ref_boxes else ([], [])

    pairs, unmatched_labels, unmatched_refs = match_by_iou([p["box"] for p in labels], ref_boxes)
    joints: List[Any] = []
    for i, j in pairs:
        box = ref_boxes[j]
        area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        joints.extend(keypoint_similarities(labels[i]["kpts"], ref_kpts[j], ref_scores[j], ref_area=area))
    return {
        "image_path": candidate.image_path,
        "structural_pass": candidate.structural_pass,
        "two_stage_pass": candidate.two_stage_pass,
        "ref_persons": len(ref_boxes),
        "label_persons": len(labels),
        "missed_persons": len(unmatched_refs),
        "extra_persons": len(unmatched_labels),
        "joints": joints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit pseudo-labels with an independent pose estimator")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    run_dir = resolve_run_dir(config)
    cfg: Dict[str, Any] = config.get("audit_pseudo_labels", {})

    candidates, counts = join_candidates(
        read_jsonl(Path(str(cfg["filter1_scores"]))),
        read_jsonl(Path(str(cfg["filter2_scores"]))),
        read_jsonl(Path(str(cfg["annotation_manifest"]))),
        semantic_threshold=float(cfg["semantic_threshold"]),
    )
    rng = random.Random(int(cfg.get("seed", 0)))
    per_stratum = int(cfg.get("per_stratum", 200))
    strata = {
        "structural_accept": [c for c in candidates if c.structural_pass],
        "structural_reject": [c for c in candidates if not c.structural_pass],
    }
    body = load_reference_estimator(str(cfg.get("rtm_mode", "balanced")), str(cfg.get("device", "cpu")))

    records: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {"stage": "audit_pseudo_labels", "pool_counts": counts, "strata": {}}
    for name, pool in strata.items():
        sample = rng.sample(pool, min(per_stratum, len(pool)))
        stratum_records = [audit_image(body, c) for c in sample]
        for r in stratum_records:
            r["stratum"] = name
        records.extend(stratum_records)
        report["strata"][name] = {"pool_size": len(pool), **summarize_agreement(stratum_records)}

    out_dir = run_dir / "audit"
    write_jsonl(out_dir / "records.jsonl", records)
    write_json(out_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
