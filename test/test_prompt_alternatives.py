from __future__ import annotations

import random
import unittest

from synth.comfyui_workflow import sample_prompt_alternatives, set_workflow_prompt_text


class PromptAlternativesTest(unittest.TestCase):
    def test_each_group_resolves_to_one_option(self) -> None:
        text = "a {child|adult} in a {park|street|room}, {no braces here}"
        out = sample_prompt_alternatives(text, random.Random(0))
        self.assertNotIn("|", out)
        self.assertIn("{no braces here}", out)  # groups without | are left alone
        self.assertTrue(out.startswith("a child") or out.startswith("a adult"))

    def test_workflow_prompt_is_seeded_per_sample(self) -> None:
        cfg = {"node_id": "6", "text_template": "{x|y|z} {p|q|r|s}", "render_template": False,
               "sample_alternatives": True}

        def prompt(idx: int) -> str:
            workflow: dict = {}
            return set_workflow_prompt_text(workflow, cfg, {}, sample_idx=idx, seed=100 + idx)

        self.assertEqual(prompt(3), prompt(3))
        self.assertGreater(len({prompt(i) for i in range(30)}), 3)
        off = dict(cfg, sample_alternatives=False)
        self.assertEqual(set_workflow_prompt_text({}, off, {}, sample_idx=0, seed=1), "{x|y|z} {p|q|r|s}")


if __name__ == "__main__":
    unittest.main()
