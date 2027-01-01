from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml  # type: ignore

from common.study_stats import describe, paired_differences, t_critical_95
from eval.summarize_pose_study import summarize_study
from pipelines.pose_study_plan import assign_device, deep_merge, expand_study, render
from pipelines.run_pose_study import filter_cells

ROOT = Path(__file__).resolve().parents[1]


def _study(artifacts_root: str) -> dict:
    return {
        "study": {
            "name": "unit",
            "artifacts_root": artifacts_root,
            "seeds": [0, 1],
            "reference_condition": "base",
            "vars": {"slots": 4},
            "defaults": {
                "pipeline": {"steps": ["build_mixed"]},
                "build_mixed": {"seed": "{seed}", "out": "{run_dir}/x"},
                "train_yolo": {"device": "7", "seed": "{seed}"},
            },
        },
        "conditions": [
            {"name": "base", "reference": None},
            {"name": "dup", "build_mixed": {"extra_train_slots": "{slots}"}},
            {
                "name": "g_r{real}_x{synth}",
                "matrix": {"real": [10, 20], "synth": [0, 2]},
                "reference": "g_r{real}_x0",
                "build_mixed": {"real_count": "{real}", "synth_count": "{synth}"},
            },
            {"name": "once", "seeds": [0], "pipeline": {"steps": ["build_mixed", "eval_yolo_pose"]}},
            {"name": "multi", "seeds": [0], "reference": ["base", "dup", "multi"]},
        ],
    }


class StudyPlanTest(unittest.TestCase):
    def test_render_keeps_types_for_whole_placeholders(self) -> None:
        self.assertEqual(render("{n}", {"n": 3}), 3)
        self.assertEqual(render("a_{n}_{missing}", {"n": 3}), "a_3_{missing}")
        self.assertEqual(render({"k": ["{n}"]}, {"n": None}), {"k": [None]})

    def test_deep_merge_replaces_lists(self) -> None:
        merged = deep_merge({"a": {"b": 1, "l": [1, 2]}}, {"a": {"c": 2, "l": [3]}})
        self.assertEqual(merged, {"a": {"b": 1, "c": 2, "l": [3]}})

    def test_expand_study_cells(self) -> None:
        cells = expand_study(_study("/tmp/art"))
        ids = [c.cell_id for c in cells]
        self.assertEqual(len(cells), 2 + 2 + 4 * 2 + 1 + 1)
        # Seeds are interleaved: every seed-0 cell comes before any seed-1 cell.
        self.assertEqual(max(i for i, c in enumerate(cells) if c.seed == 0) + 1, 8)
        self.assertIn("g_r20_x2__s1", ids)

        by_id = {c.cell_id: c for c in cells}
        grid = by_id["g_r20_x2__s1"]
        self.assertEqual(grid.references, ["g_r20_x0"])
        self.assertEqual(grid.config["build_mixed"]["real_count"], 20)
        self.assertEqual(grid.config["build_mixed"]["seed"], 1)
        self.assertEqual(grid.config["build_mixed"]["out"], "/tmp/art/unit/g_r20_x2__s1/x")
        self.assertEqual(grid.config["run"], {"run_id": "g_r20_x2__s1", "artifacts_root": "/tmp/art/unit"})
        self.assertEqual(by_id["g_r20_x0__s0"].references, [])  # its own reference
        self.assertEqual(by_id["base__s0"].references, [])
        self.assertEqual(by_id["dup__s0"].references, ["base"])
        self.assertEqual(by_id["multi__s0"].references, ["base", "dup"])
        self.assertEqual(by_id["dup__s0"].config["build_mixed"]["extra_train_slots"], 4)
        self.assertEqual(by_id["once__s0"].steps, ["build_mixed", "eval_yolo_pose"])
        self.assertNotIn("once__s1", ids)

        self.assertEqual(assign_device(grid.config, "0")["train_yolo"]["device"], "0")
        self.assertEqual(grid.config["train_yolo"]["device"], "7")  # original untouched

    def test_filter_cells_by_glob_and_seed(self) -> None:
        cells = expand_study(_study("/tmp/art"))
        picked = filter_cells(cells, only="g_r10_*,dup", seeds="1")
        self.assertEqual(sorted(c.cell_id for c in picked), ["dup__s1", "g_r10_x0__s1", "g_r10_x2__s1"])


class StudyRunnerTest(unittest.TestCase):
    def test_runner_executes_build_only_cells_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pose_study_run_") as tmp:
            tmp_root = Path(tmp)
            real = tmp_root / "real"
            holdout = tmp_root / "holdout"
            for root, split, stems in ((real, "train", ["a", "b"]), (real, "val", ["v"]), (holdout, "test", ["h"])):
                (root / "images" / split).mkdir(parents=True, exist_ok=True)
                (root / "labels" / split).mkdir(parents=True, exist_ok=True)
                for stem in stems:
                    (root / "images" / split / f"{stem}.jpg").write_bytes(b"x")
                    (root / "labels" / split / f"{stem}.txt").write_text("0 .5 .5 .5 .5\n", encoding="utf-8")
            study = {
                "study": {
                    "name": "cpu_smoke",
                    "artifacts_root": str(tmp_root / "artifacts"),
                    "seeds": [0, 1],
                    "devices": ["cpu"],
                    "jobs_per_device": 2,
                    "defaults": {
                        "pipeline": {"steps": ["build_mixed"]},
                        "build_mixed": {
                            "output_name": "train_set",
                            "real_train_dataset": str(real),
                            "shared_eval_dataset": str(holdout),
                            "checkpoint_val": "anchor",
                            "seed": "{seed}",
                        },
                    },
                },
                "conditions": [{"name": "real"}, {"name": "dup", "build_mixed": {"extra_train_slots": 3}}],
            }
            study_path = tmp_root / "study.yaml"
            study_path.write_text(yaml.safe_dump(study), encoding="utf-8")
            cmd = [sys.executable, "pipelines/run_pose_study.py", "--study", str(study_path)]
            subprocess.run(cmd + ["--dry-run"], cwd=ROOT, check=True, capture_output=True)
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)

            study_dir = tmp_root / "artifacts" / "cpu_smoke"
            report = json.loads((study_dir / "dup__s1" / "label" / "train_set" / "report.json").read_text())
            self.assertEqual(report["total_train_images"], 5)
            meta = json.loads((study_dir / "dup__s1" / "pipeline" / "study_cell.json").read_text())
            self.assertEqual(meta["seed"], 1)
            # Second run finds every cell complete.
            rerun = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
            self.assertIn("4 cells already complete; running 0", rerun.stdout)


class StudyStatsTest(unittest.TestCase):
    def test_describe_and_paired_differences(self) -> None:
        stats = describe([1.0, 2.0, 3.0])
        self.assertAlmostEqual(stats["mean"], 2.0)
        self.assertAlmostEqual(stats["std"], 1.0)
        self.assertAlmostEqual(stats["ci95"], t_critical_95(2) / math.sqrt(3))
        self.assertTrue(math.isnan(describe([5.0])["std"]))

        paired = paired_differences({0: 0.5, 1: 0.6, 2: 0.7, 3: 0.9}, {0: 0.4, 1: 0.6, 2: 0.5})
        self.assertEqual(paired["n"], 3)  # seed 3 has no reference
        self.assertAlmostEqual(paired["mean"], (0.1 + 0.0 + 0.2) / 3)
        self.assertEqual(paired["positive"], 2)

    def test_summarize_study_reads_cell_reports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pose_study_summary_") as tmp:
            study_dir = Path(tmp)
            values = {"A": [0.70, 0.72], "D": [0.73, 0.76]}
            for condition, maps in values.items():
                for seed, value in enumerate(maps):
                    cell = study_dir / f"{condition}__s{seed}"
                    (cell / "pipeline").mkdir(parents=True)
                    (cell / "eval_yolo_pose").mkdir()
                    (cell / "train_yolo_pose").mkdir()
                    (cell / "pipeline" / "study_cell.json").write_text(
                        json.dumps({"cell_id": cell.name, "condition": condition, "seed": seed,
                                    "references": ["A"] if condition == "D" else [], "variables": {}}),
                        encoding="utf-8",
                    )
                    (cell / "train_yolo_pose" / "report.json").write_text(
                        json.dumps({"dataset_summary": {"train_images": 10}, "updates": {"optimizer_steps": 7}}),
                        encoding="utf-8",
                    )
                    (cell / "eval_yolo_pose" / "report.json").write_text(
                        json.dumps({"targets": {"holdout": {"metrics": {"metrics/mAP50(P)": value,
                                                                         "metrics/mAP50-95(P)": value / 2}}}}),
                        encoding="utf-8",
                    )
            summary = summarize_study(study_dir)
            self.assertEqual(summary["result_rows"], 4)
            with (study_dir / "paired.csv").open(encoding="utf-8") as f:
                paired = list(csv.DictReader(f))
            self.assertEqual(len(paired), 1)
            self.assertEqual(paired[0]["condition"], "D")
            self.assertAlmostEqual(float(paired[0]["pose_map50_diff"]), 0.035)
            self.assertEqual(paired[0]["pose_map50_positive"], "2")
            self.assertIn("| D | A | holdout |", (study_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
