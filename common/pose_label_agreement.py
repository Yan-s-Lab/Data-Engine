"""Agreement between YOLO-pose pseudo-labels and an independent reference pose estimator.

Used to audit pseudo-labels without ground truth: persons are matched by box IoU, and each
keypoint is scored with the COCO object-keypoint similarity (OKS) term against the
reference prediction. A keypoint counts as incorrect when its similarity is below 0.5.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

# COCO keypoint sigmas (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles).
COCO_SIGMAS = [0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
               0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089]


def parse_yolo_pose_label(text: str, width: int, height: int) -> List[Dict[str, Any]]:
    """Parse YOLO-pose label lines into pixel boxes [x1, y1, x2, y2] and (x, y, v) keypoints."""
    persons: List[Dict[str, Any]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5 + 17 * 3:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        box = [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]
        kpts = []
        for k in range(17):
            x, y, v = parts[5 + 3 * k: 8 + 3 * k]
            kpts.append((float(x) * width, float(y) * height, int(float(v))))
        persons.append({"box": box, "kpts": kpts})
    return persons


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_by_iou(
    boxes: Sequence[Sequence[float]],
    ref_boxes: Sequence[Sequence[float]],
    *,
    threshold: float = 0.5,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy one-to-one matching by IoU. Returns (pairs, unmatched boxes, unmatched refs)."""
    candidates = sorted(
        ((box_iou(b, r), i, j) for i, b in enumerate(boxes) for j, r in enumerate(ref_boxes)),
        reverse=True,
    )
    used_i: set[int] = set()
    used_j: set[int] = set()
    pairs: List[Tuple[int, int]] = []
    for iou, i, j in candidates:
        if iou < threshold:
            break
        if i in used_i or j in used_j:
            continue
        pairs.append((i, j))
        used_i.add(i)
        used_j.add(j)
    return (
        pairs,
        [i for i in range(len(boxes)) if i not in used_i],
        [j for j in range(len(ref_boxes)) if j not in used_j],
    )


def keypoint_similarities(
    kpts: Sequence[Tuple[float, float, int]],
    ref_kpts: Sequence[Sequence[float]],
    ref_scores: Sequence[float],
    *,
    ref_area: float,
    ref_score_threshold: float = 0.3,
) -> List[Tuple[int, int, float]]:
    """Per-joint (joint index, label visibility, OKS similarity) for joints the reference sees.

    Joints the pseudo-label marks absent (v = 0) get similarity 0: the reference sees a
    joint the label omits.
    """
    out: List[Tuple[int, int, float]] = []
    scale2 = max(ref_area, 1.0)
    for k in range(17):
        if ref_scores[k] < ref_score_threshold:
            continue
        x, y, v = kpts[k]
        if v == 0:
            out.append((k, 0, 0.0))
            continue
        d2 = (x - ref_kpts[k][0]) ** 2 + (y - ref_kpts[k][1]) ** 2
        out.append((k, v, math.exp(-d2 / (2.0 * scale2 * (2 * COCO_SIGMAS[k]) ** 2))))
    return out


def summarize_agreement(records: Sequence[Dict[str, Any]], *, incorrect_below: float = 0.5) -> Dict[str, Any]:
    """Aggregate per-image audit records into miss/extra rates and keypoint error rates."""
    ref_persons = sum(r["ref_persons"] for r in records)
    label_persons = sum(r["label_persons"] for r in records)
    missed = sum(r["missed_persons"] for r in records)
    extra = sum(r["extra_persons"] for r in records)
    joints = [j for r in records for j in r["joints"]]

    def error_rate(selected: List[Tuple[int, int, float]]) -> float:
        return sum(1 for _, _, s in selected if s < incorrect_below) / len(selected) if selected else float("nan")

    visible = [j for j in joints if j[1] == 2]
    occluded = [j for j in joints if j[1] == 1]
    absent = [j for j in joints if j[1] == 0]
    sims = [s for _, v, s in joints if v > 0]
    return {
        "images": len(records),
        "ref_persons": ref_persons,
        "label_persons": label_persons,
        "person_miss_rate": missed / ref_persons if ref_persons else float("nan"),
        "person_extra_rate": extra / label_persons if label_persons else float("nan"),
        "joints_compared": len(joints),
        "keypoint_error_rate": error_rate([j for j in joints if j[1] > 0]),
        "keypoint_error_rate_visible": error_rate(visible),
        "keypoint_error_rate_occluded": error_rate(occluded),
        "occluded_joint_share": len(occluded) / len(joints) if joints else float("nan"),
        "label_missing_joint_rate": len(absent) / len(joints) if joints else float("nan"),
        "mean_keypoint_similarity": sum(sims) / len(sims) if sims else float("nan"),
    }
