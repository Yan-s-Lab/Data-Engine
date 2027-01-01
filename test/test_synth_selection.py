from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml  # type: ignore

from common.real_subset import list_split_samples, subsample
from common.synth_selection import (
    STRATEGIES,
    build_anchor_provenance,
    join_candidates,
    restrict_to_anchor_scope,
    resolve_k,
    select_candidates,
    structural_rank,
)

SCRIPT_PATH = Path("filter/filter_stages/selection/main.py")


def _pool(n: int = 8) -> tuple:
    """Parent pool: even images pass semantic, images < 4 pass structural, image 7 unlabeled."""
    f1, f2, ann = [], [], []
    for i in range(n):
        path = f"/pool/gen_{i}.png"
        threshold = float(i) if i % 2 == 0 else float(i) + 1.0  # margin = i
        f1.append({"sample_id": f"row_{i}", "image_path": path, "margin": float(i), "threshold": threshold})
        f2.append(
            {
                "sample_id": f"row_{i}",
                "image_path": path,
                "raw_gate_decision": "accept" if i < 4 else "reject",
                "valid_keypoints": 17 - i,
                "mean_keypoint_score": 0.9 - 0.05 * i,
                "pose_score": 0.8,
            }
        )
        if i != 7:
            ann.append({"sample_id": f"row_{i}", "image_path": path, "label_path": f"/labels/gen_{i}.txt", "n_persons": 1})
    return f1, f2, ann


class SynthSelectionTest(unittest.TestCase):
    def test_join_counts_each_stage_over_the_same_pool(self) -> None:
        candidates, counts = join_candidates(*_pool())
        self.assertEqual(counts["parent_pool"], 8)
        self.assertEqual(counts["unlabeled"], 1)
        self.assertEqual(counts["eligible"], 7)
        self.assertEqual(counts["semantic_pass"], 4)  # 0, 2, 4, 6
        self.assertEqual(counts["structural_pass"], 4)  # 0..3
        self.assertEqual(counts["two_stage_pass"], 2)  # 0, 2
        self.assertEqual(resolve_k("two_stage", candidates), 2)

    def test_join_requires_filter2_scores_for_the_full_pool(self) -> None:
        f1, f2, ann = _pool()
        with self.assertRaisesRegex(ValueError, "rerun filter2"):
            join_candidates(f1, f2[:4], ann)

    def test_join_rejects_colliding_label_files(self) -> None:
        f1, f2, ann = _pool()
        ann[1]["label_path"] = ann[0]["label_path"]
        with self.assertRaisesRegex(ValueError, "duplicate label_path"):
            join_candidates(f1, f2, ann)

    def test_strategies_return_k_from_their_own_subpool(self) -> None:
        candidates, _ = join_candidates(*_pool())
        by_name = {Path(c.image_path).name: c for c in candidates}

        semantic = select_candidates(candidates, strategy="semantic_topk", k=2, seed=0)
        self.assertEqual({Path(c.image_path).name for c in semantic}, {"gen_6.png", "gen_5.png"})

        structural = select_candidates(candidates, strategy="structural_topk", k=2, seed=0)
        self.assertEqual({Path(c.image_path).name for c in structural}, {"gen_0.png", "gen_1.png"})

        two_stage = select_candidates(candidates, strategy="two_stage_gate", k=2, seed=5)
        self.assertTrue(all(c.two_stage_pass for c in two_stage))

        rejected = select_candidates(candidates, strategy="two_stage_reject", k=3, seed=5)
        self.assertTrue(all(not c.two_stage_pass for c in rejected))

        for strategy in STRATEGIES:
            chosen = select_candidates(candidates, strategy=strategy, k=2, seed=1)
            self.assertEqual(len({c.image_path for c in chosen}), 2, strategy)
        self.assertGreater(structural_rank(by_name["gen_0.png"]), structural_rank(by_name["gen_3.png"]))

    def test_random_is_seeded_and_k_larger_than_pool_fails(self) -> None:
        candidates, _ = join_candidates(*_pool())
        a = select_candidates(candidates, strategy="random", k=3, seed=11)
        b = select_candidates(candidates, strategy="random", k=3, seed=11)
        self.assertEqual([c.image_path for c in a], [c.image_path for c in b])
        with self.assertRaisesRegex(ValueError, "fewer than k"):
            select_candidates(candidates, strategy="two_stage_gate", k=3, seed=0)

    def test_stage_writes_selection_manifest(self) -> None:
        f1, f2, ann = _pool()
        with tempfile.TemporaryDirectory(prefix="select_synth_") as tmp:
            tmp_root = Path(tmp)
            paths = {}
            for name, rows in (("f1", f1), ("f2", f2), ("ann", ann)):
                paths[name] = tmp_root / f"{name}.jsonl"
                paths[name].write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            config_path = tmp_root / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "run": {"run_id": "sel", "artifacts_root": str(tmp_root / "artifacts")},
                        "select_synth": {
                            "filter1_scores": str(paths["f1"]),
                            "filter2_scores": str(paths["f2"]),
                            "annotation_manifest": str(paths["ann"]),
                            "strategy": "random",
                            "k": "two_stage",
                            "seed": 0,
                        },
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
            out = tmp_root / "artifacts" / "sel" / "label" / "synth_selection"
            rows = [json.loads(line) for line in (out / "selection.jsonl").read_text().splitlines()]
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(len(rows), 2)
            self.assertEqual(report["k"], 2)
            self.assertEqual(report["counts"]["two_stage_pass"], 2)
            self.assertTrue(all("label_path" in r and "image_path" in r for r in rows))


class AnchorScopeTest(unittest.TestCase):
    def test_provenance_and_scope_restriction(self) -> None:
        f1, f2, ann = _pool()
        generation = [
            {"synthetic_image_path": f"/pool/gen_{i}.png", "guide_type": "prompt"} if i % 3 == 0 else
            {"synthetic_image_path": f"/pool/gen_{i}.png", "guide_type": "image_guided", "guide_image_id": f"a{i % 2}"}
            for i in range(8)
        ]
        anchors = [{"sample_id": "a0", "coco_image_id": 100}, {"sample_id": "a1", "coco_image_id": 101}]
        provenance = build_anchor_provenance(generation, anchors)
        candidates, _ = join_candidates(f1, f2, ann, provenance=provenance)
        by_name = {Path(c.image_path).name: c for c in candidates}
        self.assertIsNone(by_name["gen_0.png"].anchor_coco_id)  # prompt-only
        self.assertEqual(by_name["gen_1.png"].anchor_coco_id, 101)
        kept = {Path(c.image_path).name for c in restrict_to_anchor_scope(candidates, {100})}
        # prompt-only (0, 3, 6) plus image-guided with anchor 100 (even indices 2, 4)
        self.assertEqual(kept, {"gen_0.png", "gen_2.png", "gen_3.png", "gen_4.png", "gen_6.png"})

    def test_unknown_provenance_fails(self) -> None:
        f1, f2, ann = _pool()
        with self.assertRaisesRegex(ValueError, "no generation provenance"):
            join_candidates(f1, f2, ann, provenance={})
        with self.assertRaisesRegex(ValueError, "unknown anchor"):
            build_anchor_provenance([{"synthetic_image_path": "/x.png", "guide_type": "image_guided",
                                      "guide_image_id": "missing"}], [])

    def test_scope_subset_matches_build_mixed_rule(self) -> None:
        stage = __import__("importlib").import_module("importlib.util")
        spec = stage.spec_from_file_location("selection_main", SCRIPT_PATH)
        module = stage.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix="scope_subset_") as tmp:
            root = Path(tmp)
            (root / "images" / "train").mkdir(parents=True)
            for i in range(1, 21):
                (root / "images" / "train" / f"{i:012d}.jpg").write_bytes(b"x")
            ids = module.scope_anchor_ids({"real_train_dataset": str(root), "real_count": 7, "seed": 3})
            expected = {int(s.image.stem) for s in subsample(list_split_samples(root, "train"), 7, seed=3, name="x")}
            self.assertEqual(ids, expected)
            self.assertEqual(len(ids), 7)


if __name__ == "__main__":
    unittest.main()
