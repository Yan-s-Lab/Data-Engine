from __future__ import annotations

import math
import unittest

from common.pose_label_agreement import (
    box_iou,
    keypoint_similarities,
    match_by_iou,
    parse_yolo_pose_label,
    summarize_agreement,
)


def _label_line(cx: float, cy: float, w: float, h: float, v: int = 2) -> str:
    kps = " ".join(f"{cx:.3f} {cy:.3f} {v}" for _ in range(17))
    return f"0 {cx} {cy} {w} {h} {kps}"


class PoseLabelAgreementTest(unittest.TestCase):
    def test_parse_converts_to_pixels(self) -> None:
        persons = parse_yolo_pose_label(_label_line(0.5, 0.5, 0.2, 0.4) + "\n", 100, 200)
        self.assertEqual(len(persons), 1)
        self.assertEqual([round(v, 3) for v in persons[0]["box"]], [40.0, 60.0, 60.0, 140.0])
        self.assertEqual(persons[0]["kpts"][0], (50.0, 100.0, 2))

    def test_iou_matching_is_one_to_one(self) -> None:
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        pairs, unmatched, unmatched_ref = match_by_iou(
            [[0, 0, 10, 10], [100, 100, 110, 110]], [[1, 1, 10, 10], [0, 0, 9, 9], [50, 50, 60, 60]]
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(unmatched, [1])
        self.assertEqual(len(unmatched_ref), 2)

    def test_keypoint_similarity_and_summary(self) -> None:
        kpts = [(10.0, 10.0, 2)] * 15 + [(10.0, 10.0, 1), (0.0, 0.0, 0)]
        ref = [(10.0, 10.0)] * 16 + [(50.0, 50.0)]
        scores = [0.9] * 16 + [0.9]
        joints = keypoint_similarities(kpts, ref, scores, ref_area=100.0)
        self.assertEqual(len(joints), 17)
        self.assertTrue(all(math.isclose(s, 1.0) for _, v, s in joints if v > 0))
        self.assertEqual(joints[-1], (16, 0, 0.0))
        # Low-confidence reference joints are skipped.
        self.assertEqual(len(keypoint_similarities(kpts, ref, [0.1] * 17, ref_area=100.0)), 0)

        summary = summarize_agreement([
            {"ref_persons": 2, "label_persons": 1, "missed_persons": 1, "extra_persons": 0, "joints": joints},
            {"ref_persons": 1, "label_persons": 2, "missed_persons": 0, "extra_persons": 1,
             "joints": [(0, 2, 0.2), (1, 1, 0.9)]},
        ])
        self.assertAlmostEqual(summary["person_miss_rate"], 1 / 3)
        self.assertAlmostEqual(summary["person_extra_rate"], 1 / 3)
        self.assertAlmostEqual(summary["keypoint_error_rate_visible"], 1 / 16)  # 15 good + 1 bad visible
        self.assertAlmostEqual(summary["keypoint_error_rate_occluded"], 0.0)
        self.assertAlmostEqual(summary["label_missing_joint_rate"], 1 / 19)


if __name__ == "__main__":
    unittest.main()
