"""Paired selection of synthetic samples from one scored parent pool.

Every strategy draws from the same parent pool and returns the same number of samples
``k``, so downstream differences come from *which* samples were selected rather than
from pool provenance or pool size.

Strategies:
  random            seeded uniform sample from all eligible samples
  semantic_topk     k highest SigLIP2 margins
  structural_topk   k highest structural scores (valid keypoints, mean keypoint confidence)
  semantic_gate     seeded sample from samples passing the semantic threshold
  structural_gate   seeded sample from samples passing the structural gate
  two_stage_gate    seeded sample from samples passing both (the pipeline's curated set)
  two_stage_reject  seeded sample from samples failing either stage (what curation discards)

A sample is eligible when it has filter1 and filter2 scores and a pseudo-label file.

Anchor scope: image-guided samples are generated from the edge map of a real anchor
image. ``restrict_to_anchor_scope`` keeps prompt-only samples and only those image-guided
samples whose anchor lies in a given real subset, so a low-budget condition does not see
pose structure from real images outside its own budget.
"""
from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

STRATEGIES = (
    "random",
    "semantic_topk",
    "structural_topk",
    "semantic_gate",
    "structural_gate",
    "two_stage_gate",
    "two_stage_reject",
)
K_TWO_STAGE = "two_stage"


@dataclass(frozen=True)
class Candidate:
    image_path: str
    label_path: str
    sample_id: str
    n_persons: int
    margin: float
    semantic_pass: bool
    structural_pass: bool
    valid_keypoints: int
    mean_keypoint_score: float
    pose_score: float
    anchor_coco_id: int | None = None  # None: prompt-only (no real anchor)

    @property
    def two_stage_pass(self) -> bool:
        return self.semantic_pass and self.structural_pass

    def to_row(self) -> Dict[str, Any]:
        row = asdict(self)
        row["two_stage_pass"] = self.two_stage_pass
        return row


def path_key(raw: str) -> str:
    return os.path.realpath(os.path.expanduser(str(raw).strip()))


def _index_by_path(rows: Iterable[Mapping[str, Any]], *, source: str) -> Dict[str, Mapping[str, Any]]:
    index: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        raw = str(row.get("image_path", "")).strip()
        if not raw:
            raise ValueError(f"{source} row missing image_path")
        index[path_key(raw)] = row
    return index


def join_candidates(
    filter1_rows: Sequence[Mapping[str, Any]],
    filter2_rows: Sequence[Mapping[str, Any]],
    annotation_rows: Sequence[Mapping[str, Any]],
    *,
    semantic_threshold: float | None = None,
    provenance: Mapping[str, int | None] | None = None,
) -> Tuple[List[Candidate], Dict[str, int]]:
    """Join per-stage scores on image path; the parent pool is every filter1-scored image.

    ``provenance`` (from ``build_anchor_provenance``) records each image's real anchor.
    """
    f1 = _index_by_path(filter1_rows, source="filter1_scores")
    f2 = _index_by_path(filter2_rows, source="filter2_scores")
    labels = _index_by_path(annotation_rows, source="annotation_manifest")

    missing_f2 = [key for key in f1 if key not in f2]
    if missing_f2:
        raise ValueError(
            f"filter2 scores cover {len(f1) - len(missing_f2)} of {len(f1)} parent-pool images; "
            "rerun filter2 with phase2_roi_pose.input_manifest set to the full parent pool "
            f"(first missing: {missing_f2[0]})"
        )

    candidates: List[Candidate] = []
    unlabeled = 0
    for key, s1 in f1.items():
        ann = labels.get(key)
        if ann is None or not str(ann.get("label_path", "")).strip():
            unlabeled += 1
            continue
        s2 = f2[key]
        threshold = semantic_threshold if semantic_threshold is not None else s1.get("threshold")
        if threshold is None:
            raise ValueError("semantic threshold missing: set select_synth.semantic_threshold")
        if provenance is not None and key not in provenance:
            raise ValueError(f"no generation provenance for pool image: {key}")
        margin = float(s1.get("margin", float("-inf")))
        gate = str(s2.get("raw_gate_decision", s2.get("decision", ""))).strip().lower()
        candidates.append(
            Candidate(
                image_path=key,
                label_path=path_key(str(ann["label_path"])),
                sample_id=str(s1.get("sample_id", ann.get("sample_id", ""))),
                n_persons=int(ann.get("n_persons", 0)),
                margin=margin,
                semantic_pass=margin >= float(threshold),
                structural_pass=gate == "accept",
                valid_keypoints=int(s2.get("valid_keypoints", 0)),
                mean_keypoint_score=float(s2.get("mean_keypoint_score", 0.0)),
                pose_score=float(s2.get("pose_score", 0.0)),
                anchor_coco_id=provenance.get(key) if provenance is not None else None,
            )
        )

    _check_unique(candidates, lambda c: c.label_path, what="label_path")
    _check_unique(candidates, lambda c: Path(c.image_path).name, what="image file name")

    counts = {
        "parent_pool": len(f1),
        "unlabeled": unlabeled,
        "eligible": len(candidates),
        "semantic_pass": sum(c.semantic_pass for c in candidates),
        "structural_pass": sum(c.structural_pass for c in candidates),
        "two_stage_pass": sum(c.two_stage_pass for c in candidates),
    }
    return sorted(candidates, key=lambda c: c.image_path), counts


def _check_unique(candidates: Sequence[Candidate], key: Callable[[Candidate], str], *, what: str) -> None:
    seen: Dict[str, str] = {}
    for c in candidates:
        value = key(c)
        if value in seen:
            raise ValueError(f"duplicate {what} across parent pool: {seen[value]} and {c.image_path}")
        seen[value] = c.image_path


def build_anchor_provenance(
    generation_rows: Iterable[Mapping[str, Any]],
    anchor_rows: Iterable[Mapping[str, Any]],
) -> Dict[str, int | None]:
    """Map each generated image path to the COCO id of its anchor (None for prompt-only)."""
    anchor_ids = {str(r["sample_id"]): int(r["coco_image_id"]) for r in anchor_rows}
    provenance: Dict[str, int | None] = {}
    for row in generation_rows:
        path = str(row.get("synthetic_image_path") or row.get("image_path") or "").strip()
        if not path:
            raise ValueError("generation row missing synthetic_image_path")
        if str(row.get("guide_type", "")).strip() == "prompt":
            provenance[path_key(path)] = None
            continue
        guide = str(row.get("guide_image_id", "")).strip()
        if guide not in anchor_ids:
            raise ValueError(f"image-guided sample with unknown anchor {guide!r}: {path}")
        provenance[path_key(path)] = anchor_ids[guide]
    return provenance


def restrict_to_anchor_scope(candidates: Sequence[Candidate], allowed_anchor_ids: set[int]) -> List[Candidate]:
    """Keep prompt-only samples and image-guided samples whose anchor is allowed."""
    return [c for c in candidates if c.anchor_coco_id is None or c.anchor_coco_id in allowed_anchor_ids]


def structural_rank(c: Candidate) -> Tuple[int, float, float]:
    return (c.valid_keypoints, c.mean_keypoint_score, c.pose_score)


def resolve_k(k_raw: Any, candidates: Sequence[Candidate]) -> int:
    if isinstance(k_raw, str) and k_raw.strip().lower() == K_TWO_STAGE:
        return sum(c.two_stage_pass for c in candidates)
    k = int(k_raw)
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    return k


def _sample(pool: Sequence[Candidate], k: int, *, seed: int, strategy: str) -> List[Candidate]:
    if k > len(pool):
        raise ValueError(f"strategy {strategy} has {len(pool)} candidates, fewer than k={k}")
    return random.Random(seed).sample(list(pool), k)


def _top(pool: Sequence[Candidate], k: int, *, rank: Callable[[Candidate], Any], strategy: str) -> List[Candidate]:
    if k > len(pool):
        raise ValueError(f"strategy {strategy} has {len(pool)} candidates, fewer than k={k}")
    # Stable sort on path first so ties break deterministically.
    ordered = sorted(sorted(pool, key=lambda c: c.image_path), key=rank, reverse=True)
    return ordered[:k]


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    strategy: str,
    k: int,
    seed: int,
) -> List[Candidate]:
    if strategy == "random":
        chosen = _sample(candidates, k, seed=seed, strategy=strategy)
    elif strategy == "semantic_topk":
        chosen = _top(candidates, k, rank=lambda c: c.margin, strategy=strategy)
    elif strategy == "structural_topk":
        chosen = _top(candidates, k, rank=structural_rank, strategy=strategy)
    elif strategy == "semantic_gate":
        chosen = _sample([c for c in candidates if c.semantic_pass], k, seed=seed, strategy=strategy)
    elif strategy == "structural_gate":
        chosen = _sample([c for c in candidates if c.structural_pass], k, seed=seed, strategy=strategy)
    elif strategy == "two_stage_gate":
        chosen = _sample([c for c in candidates if c.two_stage_pass], k, seed=seed, strategy=strategy)
    elif strategy == "two_stage_reject":
        chosen = _sample([c for c in candidates if not c.two_stage_pass], k, seed=seed, strategy=strategy)
    else:
        raise ValueError(f"unknown strategy {strategy}; expected one of {STRATEGIES}")
    return sorted(chosen, key=lambda c: c.image_path)
