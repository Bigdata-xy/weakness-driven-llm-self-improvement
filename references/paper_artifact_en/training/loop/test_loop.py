"""Synthetic software tests; no training or model measurements are claimed."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from common import ROOT, read, lr_at, select_exposure, training_row, validate


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(ROOT / "config.json")

    def test_fifteen_rounds_sixteen_updates(self):
        validate(self.cfg)
        self.assertEqual(self.cfg["rounds"], 15)
        self.assertEqual(self.cfg["updates_per_round"], 16)
        self.assertEqual(self.cfg["num_train_epochs"], 1.0)
        self.assertEqual(
            self.cfg["world_size"]
            * self.cfg["micro_batch_size"]
            * self.cfg["gradient_accumulation_steps"],
            8,
        )
        self.assertEqual(self.cfg["rounds"] * self.cfg["updates_per_round"], 240)

    def test_all_accepted_samples_are_exposed(self):
        rows = [{"id": str(i)} for i in range(128)]
        for round_number in range(1, 16):
            self.assertEqual(select_exposure(rows, self.cfg, round_number), rows)

    def test_partial_exposure_configuration_rejected(self):
        self.cfg["updates_per_round"] = 15
        with self.assertRaises(ValueError):
            validate(self.cfg)

    def test_incomplete_quota_rejected(self):
        with self.assertRaises(ValueError):
            select_exposure([{"id": str(i)} for i in range(127)], self.cfg, 1)

    def test_schedule_no_round_warmup_restart(self):
        self.assertAlmostEqual(lr_at(0, self.cfg), 2e-6)
        self.assertAlmostEqual(lr_at(16, self.cfg), 8e-6 * 0.98)
        self.assertAlmostEqual(lr_at(32, self.cfg), 8e-6 * 0.98**2)
        self.assertGreater(lr_at(16, self.cfg), lr_at(0, self.cfg))
        self.assertEqual(lr_at(100000, self.cfg), 1e-6)

    def test_complete_global_schedule(self):
        for step in range(241):
            expected = max(1e-6, 8e-6 * 0.98 ** (step / 16) * min(1, (step + 1) / 4))
            self.assertEqual(lr_at(step, self.cfg), expected)

    def test_teacher_writer_roles_and_plain_input(self):
        row = dict(id="generated", domain="tsp", level="N4", math_sha256="synthetic")
        result = dict(
            model="r0",
            accepted=True,
            raw_accepted=True,
            condition="aux",
            response="<think>Analysis</think><model>Model</model><python>pass</python>",
        )
        plain = [{"role": "system", "content": "system"}, {"role": "user", "content": "question"}]
        sample = training_row(row, result, plain, "r0", "r7")
        self.assertEqual(sample["teacher_model"], "r0")
        self.assertEqual(sample["writer_model"], "r7")
        self.assertEqual(sample["messages"][:2], plain)
        for key, value in [
            ("model", "r7"),
            ("accepted", False),
            ("condition", "no_aux"),
            ("response", "incomplete"),
        ]:
            bad = copy.deepcopy(result)
            bad[key] = value
            with self.assertRaises(ValueError):
                training_row(row, bad, plain, "r0", "r7")

    def test_plan_does_not_load_model(self):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "pipeline.py"),
                "--runtime",
                str(ROOT / "runtime.example.json"),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["rounds"], 15)
        self.assertEqual(plan["updates_per_round"], 16)
        self.assertEqual(plan["exposed_per_round"], 128)
        self.assertTrue(plan["final_dev"])

    def test_controls_cover_all_strata(self):
        from pipeline import controls

        cfg = read(ROOT.parent / "curriculum/config.json")
        for domain, levels in cfg["levels"].items():
            for level in levels:
                c = controls(domain, level)
                self.assertEqual(
                    c["n"] if domain == "tsp" else c["difficulty"],
                    int(level[1:]) if domain == "tsp" else level,
                )

    def test_training_program_is_syntactically_valid(self):
        import ast

        for file in ROOT.glob("*.py"):
            ast.parse(file.read_text())

    def test_collection_separates_current_writer_from_frozen_teacher(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        import pipeline

        calls = []

        class Env:
            def __init__(self, model, **kwargs):
                self.model = model

            def render_instance(self, spec):
                calls.append(("rewrite", self.model))
                return dict(
                    id=spec["id"],
                    domain="tsp",
                    level="N4",
                    math_sha256=spec["id"],
                    package={"question": "synthetic question"},
                )

            def _has_lower_cost_subtour(self, row):
                return True

            def collect_verify_response(self, row, **kwargs):
                calls.append(("answer", self.model))
                return dict(
                    model=self.model,
                    accepted=True,
                    raw_accepted=True,
                    condition="aux",
                    response="<think>x</think><model>x</model><python>x</python>",
                )

            def make_messages(self, row):
                return {
                    "no_aux": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
                }

            def guidance(self, row):
                return "private guidance"

        loaded = (
            SimpleNamespace(TSPEnv=Env),
            SimpleNamespace(HTTPModel=lambda url, name: name),
            None,
        )
        decision = {"budget": 2, "environments": {"tsp": {"by_level": {"N4": {"quota": 2}}}}}
        tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2, 3])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "protected_dev", return_value=(set(), set())),
            patch.object(pipeline.curriculum, "load_environment", return_value=loaded),
        ):
            rows = pipeline.collect(
                Path(tmp), decision, self.cfg, {}, "unused", "learner-r4", 5, tokenizer, set()
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual(calls, [("rewrite", "learner-r4"), ("answer", "frozen-r0")] * 2)
            self.assertTrue(all(row["teacher_model"] == "frozen-r0" for row in rows))

    def test_collection_exhaustion_never_trains_partial_data(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        import pipeline

        class Reject:
            def __init__(self, *args, **kwargs):
                pass

            def render_instance(self, spec):
                raise ValueError("Synthetic rejected rewrite")

        loaded = (
            SimpleNamespace(TSPEnv=Reject),
            SimpleNamespace(HTTPModel=lambda *args: None),
            None,
        )
        decision = {"budget": 1, "environments": {"tsp": {"by_level": {"N4": {"quota": 1}}}}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "protected_dev", return_value=(set(), set())),
            patch.object(pipeline.curriculum, "load_environment", return_value=loaded),
        ):
            with self.assertRaises(RuntimeError):
                pipeline.collect(
                    Path(tmp), decision, self.cfg, {}, "unused", "learner-r4", 5, None, set()
                )
            self.assertEqual(len(list((Path(tmp) / "attempts/tsp/N4").glob("*.json"))), 12)
            self.assertFalse((Path(tmp) / "accepted.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
