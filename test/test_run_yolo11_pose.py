from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import yaml  # type: ignore


SCRIPT_PATH = Path("train/run_yolo11_pose.py")
spec = importlib.util.spec_from_file_location("run_yolo11_pose", SCRIPT_PATH)
module = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(module)


class RunYolo11PoseHelpersTest(unittest.TestCase):
    def test_summarize_dataset_sources_counts_real_and_synth_prefixes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pose_dataset_summary_") as tmp:
            root = Path(tmp)
            (root / "images" / "train").mkdir(parents=True, exist_ok=True)
            (root / "images" / "val").mkdir(parents=True, exist_ok=True)
            for name in ("real_a.jpg", "synth_b.jpg", "synth_c.jpg"):
                (root / "images" / "train" / name).write_bytes(b"x")
            (root / "images" / "val" / "shared.jpg").write_bytes(b"x")
            dataset_yaml = root / "dataset.yaml"
            dataset_yaml.write_text(
                yaml.safe_dump(
                    {
                        "path": str(root),
                        "train": "images/train",
                        "val": "images/val",
                    }
                ),
                encoding="utf-8",
            )

            summary = module.summarize_dataset_sources(dataset_yaml)
            self.assertEqual(summary["train_images"], 3)
            self.assertEqual(summary["val_images"], 1)
            self.assertEqual(summary["real_train_images"], 1)
            self.assertEqual(summary["synth_train_images"], 2)


class RunYolo11PoseTrainArgsTest(unittest.TestCase):
    def test_update_counts_account_for_gradient_accumulation(self) -> None:
        updates = module.estimate_update_counts(train_images=1830, batch=16, epochs_completed=100)
        self.assertEqual(updates["batches_per_epoch"], 115)
        self.assertEqual(updates["train_iterations"], 11500)
        self.assertEqual(updates["gradient_accumulation"], 4)
        self.assertEqual(updates["optimizer_steps"], 2875)

    def test_count_completed_epochs_reads_results_csv(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pose_results_") as tmp:
            save_dir = Path(tmp)
            self.assertEqual(module.count_completed_epochs(save_dir, fallback=100), 100)
            (save_dir / "results.csv").write_text("epoch,loss\n1,0.5\n2,0.4\n", encoding="utf-8")
            self.assertEqual(module.count_completed_epochs(save_dir, fallback=100), 2)

    def test_train_kwargs_pass_seed_and_extra_args(self) -> None:
        kwargs = module.build_train_kwargs(
            {"seed": "3", "patience": 101, "extra_args": {"cache": "disk", "lr0": 0.002}},
            dataset_yaml=Path("d.yaml"),
            train_dir=Path("out"),
        )
        self.assertEqual(kwargs["seed"], 3)
        self.assertTrue(kwargs["deterministic"])
        self.assertEqual(kwargs["patience"], 101)
        self.assertEqual(kwargs["cache"], "disk")
        self.assertEqual(kwargs["project"], str(Path("out").resolve()))
        with self.assertRaises(ValueError):
            module.build_train_kwargs({"extra_args": {"data": "x"}}, dataset_yaml=Path("d"), train_dir=Path("o"))

    def test_build_model_transfers_init_weights(self) -> None:
        calls = []

        class FakeYOLO:
            def __init__(self, name: str) -> None:
                calls.append(("init", name))

            def load(self, weights: str) -> "FakeYOLO":
                calls.append(("load", weights))
                return self

        module.build_model(FakeYOLO, model_name="yolo11s-pose.yaml", init_weights="yolo11s-cls.pt")
        module.build_model(FakeYOLO, model_name="yolo11s-pose.pt", init_weights=None)
        self.assertEqual(
            calls,
            [("init", "yolo11s-pose.yaml"), ("load", "yolo11s-cls.pt"), ("init", "yolo11s-pose.pt")],
        )


if __name__ == "__main__":
    unittest.main()
