from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml  # type: ignore

from pipelines.run_yaml_pipeline import STAGE_TO_SCRIPT, stage_output_ok


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


anchor = _load("label/build_pose_anchor_subset.py", "build_pose_anchor_subset")
shard = _load("synth/shard_manifest.py", "shard_manifest")
calib = _load("filter/utils/calibrate_margin_threshold.py", "calibrate_margin_threshold")


def _kps(n_visible: int) -> list:
    return [10, 10, 2] * n_visible + [0, 0, 0] * (17 - n_visible)


class AnchorSubsetTest(unittest.TestCase):
    def _coco(self) -> dict:
        images = [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in range(1, 7)]
        annotations = [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 50, 50], "keypoints": _kps(15)},  # ok
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [0, 0, 50, 50], "keypoints": _kps(15)},  # 2 people
            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [0, 0, 50, 50], "keypoints": _kps(15)},
            {"id": 4, "image_id": 3, "category_id": 1, "bbox": [0, 0, 50, 50], "keypoints": _kps(5)},  # few kps
            {"id": 5, "image_id": 4, "category_id": 1, "bbox": [0, 0, 10, 10], "keypoints": _kps(15)},  # small
            {"id": 6, "image_id": 5, "category_id": 1, "bbox": [0, 0, 50, 50], "keypoints": _kps(15)},  # crowd
            {"id": 7, "image_id": 5, "category_id": 1, "iscrowd": 1, "bbox": [0, 0, 9, 9], "keypoints": _kps(0)},
            {"id": 8, "image_id": 6, "category_id": 1, "bbox": [0, 0, 50, 50], "keypoints": _kps(15)},  # not in split
        ]
        return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person"}]}

    def test_selects_only_single_person_images_from_split(self) -> None:
        selected, counts = anchor.select_single_person_images(
            self._coco(), allowed_ids={1, 2, 3, 4, 5}, min_visible_keypoints=12, min_area_ratio=0.05
        )
        self.assertEqual(selected, [1])
        self.assertEqual(counts, {"split_images": 5, "multi_person": 1, "crowd": 1,
                                  "few_keypoints": 1, "small_person": 1, "selected": 1})

    def test_stage_writes_images_and_coco_subset(self) -> None:
        with tempfile.TemporaryDirectory(prefix="anchor_subset_") as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for i in range(1, 7):
                (root / "images" / f"{i}.jpg").write_bytes(b"x")
            (root / "ann.json").write_text(json.dumps(self._coco()), encoding="utf-8")
            (root / "split_ids.json").write_text(json.dumps({"train": [1, 2, 3], "holdout_test": [6]}), encoding="utf-8")
            cfg = {
                "run": {"run_id": "anchors", "artifacts_root": str(root / "artifacts")},
                "pose_anchor_subset": {
                    "annotation_json": str(root / "ann.json"),
                    "images_dir": str(root / "images"),
                    "split_ids": str(root / "split_ids.json"),
                    "split": "train",
                },
            }
            (root / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            subprocess.run([sys.executable, "label/build_pose_anchor_subset.py", "--config", str(root / "cfg.yaml")],
                           check=True, capture_output=True)
            run_dir = root / "artifacts" / "anchors"
            out = run_dir / "label" / "anchor_subset"
            self.assertEqual(sorted(p.name for p in (out / "images").iterdir()), ["1.jpg"])
            subset = json.loads((out / "labels" / anchor.LABEL_FILE_NAME).read_text())
            self.assertEqual([img["id"] for img in subset["images"]], [1])
            self.assertEqual([a["id"] for a in subset["annotations"]], [1])
            self.assertIn("pose_anchor_subset", STAGE_TO_SCRIPT)
            self.assertTrue(stage_output_ok("pose_anchor_subset", run_dir, cfg))


class ShardAndCalibrationTest(unittest.TestCase):
    def test_round_robin_shards_cover_rows_once(self) -> None:
        rows = [{"i": i} for i in range(10)]
        parts = shard.shard_rows(rows, 4)
        self.assertEqual([len(p) for p in parts], [3, 3, 2, 2])
        self.assertEqual(sorted(r["i"] for p in parts for r in p), list(range(10)))
        self.assertEqual(parts[1], [{"i": 1}, {"i": 5}, {"i": 9}])

    def test_percentile_threshold_from_real_margins(self) -> None:
        margins = [float(i) for i in range(101)]  # 0..100
        self.assertAlmostEqual(calib.percentile(margins, 5), 5.0)
        self.assertAlmostEqual(calib.percentile([1.0, 2.0], 50), 1.5)
        report = calib.calibrate(margins, 5)
        self.assertAlmostEqual(report["threshold"], 5.0)
        self.assertAlmostEqual(report["real_pass_rate"], 96 / 101)


if __name__ == "__main__":
    unittest.main()
