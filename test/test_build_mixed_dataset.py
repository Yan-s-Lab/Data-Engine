from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml  # type: ignore


SCRIPT_PATH = Path("label/build_mixed_dataset.py")


def _write_dataset(root: Path, *, split: str, stem: str) -> None:
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (root / "images" / split / f"{stem}.jpg").write_bytes(b"img")
    (root / "labels" / split / f"{stem}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")


class BuildMixedDatasetTest(unittest.TestCase):
    def test_main_builds_train_only_mix_with_shared_eval_holdout(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_pose_") as tmp:
            tmp_root = Path(tmp)
            real_root = tmp_root / "real_train_anchor"
            synth_root = tmp_root / "filtered_synth_dataset"
            holdout_root = tmp_root / "real_test_holdout"

            _write_dataset(real_root, split="train", stem="real_pose")
            _write_dataset(real_root, split="val", stem="real_internal_val")
            _write_dataset(synth_root, split="train", stem="synth_pose")
            _write_dataset(synth_root, split="val", stem="synth_internal_val")
            _write_dataset(holdout_root, split="test", stem="shared_eval")

            config_path = tmp_root / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "run": {
                            "run_id": "mixed_run",
                            "artifacts_root": str(tmp_root / "artifacts"),
                        },
                        "build_mixed": {
                            "output_name": "real_plus_filtered_synth_dataset",
                            "real_train_dataset": str(real_root),
                            "synth_train_dataset": str(synth_root),
                            "shared_eval_dataset": str(holdout_root),
                        },
                    }
                ),
                encoding="utf-8",
            )

            subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--config", str(config_path)],
                check=True,
                cwd=Path.cwd(),
            )

            out_root = (
                tmp_root
                / "artifacts"
                / "mixed_run"
                / "label"
                / "real_plus_filtered_synth_dataset"
            )
            train_files = sorted(p.name for p in (out_root / "images" / "train").iterdir())
            val_files = sorted(p.name for p in (out_root / "images" / "val").iterdir())
            self.assertEqual(train_files, ["real_real_pose.jpg", "synth_synth_pose.jpg"])
            self.assertEqual(val_files, ["shared_eval.jpg"])
            self.assertFalse((out_root / "images" / "val" / "real_internal_val.jpg").exists())
            self.assertFalse((out_root / "images" / "val" / "synth_internal_val.jpg").exists())

            dataset_yaml = yaml.safe_load((out_root / "dataset.yaml").read_text(encoding="utf-8"))
            self.assertEqual(dataset_yaml["train"], "images/train")
            self.assertEqual(dataset_yaml["val"], "images/val")
            self.assertEqual(dataset_yaml["test"], "images/val")

            report = json.loads((out_root / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["real_train_images"], 1)
            self.assertEqual(report["synth_train_images"], 1)
            self.assertEqual(report["eval_images"], 1)


def _run_build(tmp_root: Path, build_mixed: dict, run_id: str = "mixed_run") -> Path:
    config_path = tmp_root / f"{run_id}.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "run": {"run_id": run_id, "artifacts_root": str(tmp_root / "artifacts")},
                "build_mixed": {"output_name": "train_set", **build_mixed},
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--config", str(config_path)],
        check=True,
        cwd=Path.cwd(),
        capture_output=True,
    )
    return tmp_root / "artifacts" / run_id / "label" / "train_set"


def _names(root: Path, split: str) -> list:
    return sorted(p.name for p in (root / "images" / split).iterdir())


class BuildMixedProtocolTest(unittest.TestCase):
    def _fixture(self, tmp_root: Path) -> dict:
        real_root = tmp_root / "real_train_anchor"
        synth_root = tmp_root / "synth"
        holdout_root = tmp_root / "holdout"
        for i in range(4):
            _write_dataset(real_root, split="train", stem=f"r{i}")
        _write_dataset(real_root, split="val", stem="anchor_val")
        for i in range(3):
            _write_dataset(synth_root, split="train", stem=f"s{i}")
        _write_dataset(synth_root, split="val", stem="s_val")
        _write_dataset(holdout_root, split="test", stem="holdout")
        return {
            "real_train_dataset": str(real_root),
            "shared_eval_dataset": str(holdout_root),
            "checkpoint_val": "anchor",
        }

    def test_anchor_val_keeps_holdout_out_of_checkpoint_selection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_protocol_") as tmp:
            tmp_root = Path(tmp)
            out = _run_build(tmp_root, self._fixture(tmp_root))
            self.assertEqual(_names(out, "val"), ["anchor_val.jpg"])
            self.assertEqual(_names(out, "test"), ["holdout.jpg"])
            dataset_yaml = yaml.safe_load((out / "dataset.yaml").read_text(encoding="utf-8"))
            self.assertEqual(dataset_yaml["val"], "images/val")
            self.assertEqual(dataset_yaml["test"], "images/test")
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["real_train_images"], 4)
            self.assertEqual(report["synth_train_images"], 0)
            self.assertEqual(report["checkpoint_val"], "anchor")

    def test_extra_slots_are_filled_with_real_duplicates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_protocol_") as tmp:
            tmp_root = Path(tmp)
            cfg = {**self._fixture(tmp_root), "extra_train_slots": 6, "seed": 3}
            out = _run_build(tmp_root, cfg)
            train = _names(out, "train")
            self.assertEqual(len(train), 10)
            dups = [n for n in train if n.startswith("realdup_")]
            self.assertEqual(len(dups), 6)
            # 6 duplicates over 4 real images: one full round plus two from the second round.
            self.assertEqual(sum(n.startswith("realdup_0_") for n in dups), 4)
            self.assertEqual(sum(n.startswith("realdup_1_") for n in dups), 2)
            for name in dups:
                self.assertTrue((out / "labels" / "train" / f"{Path(name).stem}.txt").exists())

    def test_synth_plus_duplicates_match_slot_budget(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_protocol_") as tmp:
            tmp_root = Path(tmp)
            cfg = {
                **self._fixture(tmp_root),
                "synth_train_dataset": str(tmp_root / "synth"),
                "synth_splits": ["train", "val"],
                "synth_count": 2,
                "extra_train_slots": 4,
                "real_count": 3,
                "seed": 1,
            }
            out = _run_build(tmp_root, cfg)
            train = _names(out, "train")
            self.assertEqual(len(train), 7)
            self.assertEqual(sum(n.startswith("real_") for n in train), 3)
            self.assertEqual(sum(n.startswith("synth_") for n in train), 2)
            self.assertEqual(sum(n.startswith("realdup_") for n in train), 2)

            again = _run_build(tmp_root, cfg, run_id="mixed_run_again")
            self.assertEqual(_names(again, "train"), train)

    def test_synth_manifest_and_hardlinks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_protocol_") as tmp:
            tmp_root = Path(tmp)
            pool = tmp_root / "pool"
            pool.mkdir()
            rows = []
            for i in range(2):
                img = pool / f"gen_{i}.png"
                lbl = pool / f"gen_{i}.txt"
                img.write_bytes(b"img")
                lbl.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
                rows.append({"image_path": str(img), "label_path": str(lbl)})
            manifest = tmp_root / "selection.jsonl"
            manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            cfg = {**self._fixture(tmp_root), "synth_manifest": str(manifest), "link_mode": "hardlink"}
            out = _run_build(tmp_root, cfg)
            self.assertIn("synth_gen_0.png", _names(out, "train"))
            self.assertEqual(
                (out / "images" / "train" / "synth_gen_0.png").stat().st_ino,
                (pool / "gen_0.png").stat().st_ino,
            )
            self.assertTrue((out / "labels" / "train" / "synth_gen_1.txt").exists())

    def test_synth_exceeding_slots_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_protocol_") as tmp:
            tmp_root = Path(tmp)
            cfg = {
                **self._fixture(tmp_root),
                "synth_train_dataset": str(tmp_root / "synth"),
                "extra_train_slots": 2,
            }
            with self.assertRaises(subprocess.CalledProcessError):
                _run_build(tmp_root, cfg)

    def test_subsamples_are_nested_for_a_fixed_seed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_protocol_") as tmp:
            tmp_root = Path(tmp)
            base = self._fixture(tmp_root)
            small = _run_build(tmp_root, {**base, "real_count": 2, "seed": 4}, run_id="small")
            large = _run_build(tmp_root, {**base, "real_count": 3, "seed": 4}, run_id="large")
            self.assertTrue(set(_names(small, "train")) < set(_names(large, "train")))

    def test_real_count_all_keeps_every_real_image(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mixed_protocol_") as tmp:
            tmp_root = Path(tmp)
            out = _run_build(tmp_root, {**self._fixture(tmp_root), "real_count": "all"})
            self.assertEqual(len(_names(out, "train")), 4)


if __name__ == "__main__":
    unittest.main()
