#!/usr/bin/env python
"""Calibrate the semantic (SigLIP2 margin) threshold from margins of REAL images.

The threshold is the q-th percentile of the margins that filter1 assigns to real
training images: a synthetic image is accepted when it scores at least as "human-pose
like" as all but the lowest q% of real images.

    python filter/utils/calibrate_margin_threshold.py \
        --scores .../filter/filter1_scores.jsonl --percentile 5 --out .../semantic_threshold.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.manifest_io import read_jsonl, write_json


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (same convention as numpy's default)."""
    if not values:
        raise ValueError("no values")
    if not 0.0 <= q <= 100.0:
        raise ValueError("percentile must be within [0, 100]")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def calibrate(margins: List[float], q: float) -> Dict[str, float]:
    threshold = percentile(margins, q)
    return {
        "percentile": q,
        "threshold": threshold,
        "n_real": len(margins),
        "real_pass_rate": sum(m >= threshold for m in margins) / len(margins),
        **{f"p{p}": percentile(margins, p) for p in (1, 5, 10, 25, 50)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic threshold from real-image margins")
    parser.add_argument("--scores", type=Path, required=True, help="filter1_scores.jsonl of real images")
    parser.add_argument("--percentile", type=float, default=5.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    margins = [float(r["margin"]) for r in read_jsonl(args.scores)]
    report = {"scores": str(args.scores), **calibrate(margins, args.percentile)}
    write_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
