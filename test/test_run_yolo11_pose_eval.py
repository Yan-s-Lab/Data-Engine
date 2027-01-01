from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT_PATH = Path("eval/run_yolo11_pose_eval.py")
spec = importlib.util.spec_from_file_location("run_yolo11_pose_eval", SCRIPT_PATH)
module = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(module)


class ResolveCheckpointTest(unittest.TestCase):
    def test_auto_reads_last_or_best_from_train_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pose_eval_ckpt_") as tmp:
            run_dir = Path(tmp)
            weights = run_dir / "train_yolo_pose" / "exp" / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"b")
            (weights / "last.pt").write_bytes(b"l")
            (run_dir / "train_yolo_pose" / "report.json").write_text(
                json.dumps({"best_ckpt": str(weights / "best.pt"), "save_dir": str(weights.parent)}),
                encoding="utf-8",
            )
            self.assertEqual(module.resolve_checkpoint("auto", run_dir=run_dir, select="best"), str(weights / "best.pt"))
            # Older reports lack last_ckpt: fall back to save_dir/weights/last.pt.
            self.assertEqual(module.resolve_checkpoint("auto", run_dir=run_dir, select="last"), str(weights / "last.pt"))
            with self.assertRaises(ValueError):
                module.resolve_checkpoint("auto", run_dir=run_dir, select="median")

    def test_explicit_paths_and_hub_names(self) -> None:
        self.assertEqual(module.resolve_checkpoint("yolo11s-pose.pt", run_dir=Path("."), select="best"), "yolo11s-pose.pt")
        with self.assertRaises(FileNotFoundError):
            module.resolve_checkpoint("missing/dir/best.pt", run_dir=Path("."), select="best")

    def test_targets_validation(self) -> None:
        legacy = module.resolve_targets({"dataset_yaml": "d.yaml", "split": "val"})
        self.assertEqual(legacy, [{"name": None, "dataset_yaml": "d.yaml", "split": "val"}])
        targets = module.resolve_targets({"targets": [{"name": "holdout", "dataset_yaml": "d.yaml"}]})
        self.assertEqual(targets[0]["split"], "test")
        with self.assertRaises(ValueError):
            module.resolve_targets({"targets": [{"name": "a", "dataset_yaml": "d"}, {"name": "a", "dataset_yaml": "d"}]})


if __name__ == "__main__":
    unittest.main()
