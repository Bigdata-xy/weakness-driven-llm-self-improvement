"""Analytic software tests only; no measured model outcomes are bundled."""

import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from allocation import allocate, aggregate_records, collection_status, largest_remainder
from run import ROOT, dev_index, read


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.c = read(ROOT / "config.json")
        self.o = dict(
            evaluation_round=0,
            seed=42,
            model_id="analytic-test",
            checkpoint_id="analytic-test",
            synthetic_test=True,
            domains={},
        )
        for env, levels in self.c["levels"].items():
            self.o["domains"][env] = {
                "by_level": {
                    level: dict(n=12, raw_correct=6, aux_correct=9, no_aux_joint_correct=3)
                    for level in levels
                }
            }

    def test_remainder(self):
        self.assertEqual(
            largest_remainder({"a": ".5", "b": ".3", "c": ".2"}, 7), {"a": 4, "b": 2, "c": 1}
        )

    def test_ties(self):
        self.assertEqual(largest_remainder({"c": 1, "b": 1, "a": 1}, 2), {"a": 1, "b": 1, "c": 0})

    def test_invalid_weights(self):
        for weights in ({"a": -1}, {"a": 0}, {"a": float("nan")}, {"a": True}):
            with self.assertRaises(ValueError):
                largest_remainder(weights, 128)

    def test_equal_environment_not_equal_strata(self):
        d = allocate(self.o, self.c)
        self.assertEqual([e["quota"] for e in d["environments"].values()], [32] * 4)
        self.assertEqual(d["environments"]["jobshop"]["by_level"]["D0"]["quota"], 6)
        self.assertEqual(d["environments"]["tsp"]["by_level"]["N4"]["quota"], 11)

    def test_zero_gap_fallback(self):
        for e in self.o["domains"].values():
            for cell in e["by_level"].values():
                cell["aux_correct"] = 0
        d = allocate(self.o, self.c)
        self.assertTrue(d["uniform_fallback"])
        self.assertEqual([e["quota"] for e in d["environments"].values()], [32] * 4)

    def test_clip_before_average(self):
        cells = self.o["domains"]["jobshop"]["by_level"]
        for cell in cells.values():
            cell.update(raw_correct=12, aux_correct=0)
        cells["D0"].update(raw_correct=0, aux_correct=12)
        d = allocate(self.o, self.c)
        self.assertAlmostEqual(d["environments"]["jobshop"]["mean_positive_gap"], 1 / 6)

    def test_joint_policy(self):
        default = allocate(self.o, self.c)
        self.c["metric_policy"] = "joint_both"
        joint = allocate(self.o, self.c)
        self.assertEqual(default["environments"]["tsp"]["by_level"]["N4"]["p_plain"], 0.5)
        self.assertEqual(joint["environments"]["tsp"]["by_level"]["N4"]["p_plain"], 0.25)
        del self.o["domains"]["tsp"]["by_level"]["N4"]["no_aux_joint_correct"]
        with self.assertRaises(ValueError):
            allocate(self.o, self.c)

    def test_timing(self):
        for t in (0, 1, 14, 15, 16):
            self.o["evaluation_round"] = t
            self.assertEqual(allocate(self.o, self.c)["training_round"], t + 1)

    def test_invalid_counts(self):
        for count in (-1, 13, True, 1.5):
            self.o["domains"]["tsp"]["by_level"]["N4"]["raw_correct"] = count
            with self.assertRaises(ValueError):
                allocate(self.o, self.c)

    def test_rates_reconstruct_integer_counts(self):
        cell = self.o["domains"]["tsp"]["by_level"]["N4"]
        del cell["raw_correct"]
        cell["raw_p1"] = 0.5
        allocate(self.o, self.c)
        for rate in (-0.5, 0.123, 1.5):
            cell["raw_p1"] = rate
            with self.assertRaises(ValueError):
                allocate(self.o, self.c)

    def test_randomized_conservation(self):
        rng = random.Random(91)
        for _ in range(200):
            for e in self.o["domains"].values():
                for cell in e["by_level"].values():
                    cell.update(raw_correct=rng.randrange(13), aux_correct=rng.randrange(13))
            d = allocate(self.o, self.c)
            self.assertEqual(sum(e["quota"] for e in d["environments"].values()), 128)
            self.assertAlmostEqual(sum(e["probability"] for e in d["environments"].values()), 1)
            for e in d["environments"].values():
                self.assertEqual(sum(s["quota"] for s in e["by_level"].values()), e["quota"])
                self.assertTrue(all(s["joint_probability"] > 0 for s in e["by_level"].values()))

    def test_small_budget_does_not_guarantee_coverage(self):
        self.c["budget"] = 1
        d = allocate(self.o, self.c)
        self.assertEqual(
            sum(
                s["quota"] == 0 for e in d["environments"].values() for s in e["by_level"].values()
            ),
            16,
        )

    def test_collection_never_transfers_quota(self):
        d = allocate(self.o, self.c)
        counts = {
            e: {s: v["quota"] for s, v in row["by_level"].items()}
            for e, row in d["environments"].items()
        }
        self.assertTrue(collection_status(d, counts)["ready"])
        counts["jobshop"]["D0"] -= 1
        status = collection_status(d, counts)
        self.assertFalse(status["ready"])
        self.assertFalse(status["quota_transferred"])
        self.assertEqual(status["missing"]["jobshop"]["D0"], 1)
        counts["jobshop"]["D0"] += 2
        with self.assertRaises(ValueError):
            collection_status(d, counts)

    def paired(self):
        index = []
        records = []
        for env, levels in self.c["levels"].items():
            for level in levels:
                for i in range(12):
                    qid = f"{level}-{i}"
                    index.append(dict(domain=env, id=qid, level=level))
                    for condition in ("no_aux", "aux"):
                        records.append(
                            dict(
                                domain=env,
                                question_id=qid,
                                level=level,
                                condition=condition,
                                status="validated",
                                model="analytic-test",
                                checkpoint_id="analytic-test",
                                seed=42,
                                raw_accepted=i < 9,
                                accepted=i < 6,
                                synthetic_test_label=True,
                            )
                        )
        return index, records

    def aggregate(self, index, records):
        return aggregate_records(
            records,
            index,
            self.c,
            evaluation_round=0,
            model_id="analytic-test",
            checkpoint_id="analytic-test",
        )

    def test_complete_pairs(self):
        index, records = self.paired()
        o = self.aggregate(index, records)
        self.assertEqual(o["domains"]["jobshop"]["by_level"]["D0"]["raw_correct"], 9)
        self.assertEqual(o["domains"]["jobshop"]["by_level"]["D0"]["aux_correct"], 6)
        self.assertTrue(allocate(o, self.c)["synthetic_test"])

    def test_bad_pairs_block_allocation(self):
        index, records = self.paired()
        for bad in (records[:-1], records + [records[0]]):
            with self.assertRaises(ValueError):
                self.aggregate(index, bad)
        for key, value in [
            ("model", "other"),
            ("seed", 43),
            ("status", "error"),
            ("checkpoint_id", "other"),
            ("accepted", 1),
            ("level", "missing"),
        ]:
            bad = copy.deepcopy(records)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                self.aggregate(index, bad)

    def test_cli_detached(self):
        import shutil

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for file in ("allocation.py", "run.py", "config.json"):
                shutil.copy(ROOT / file, directory / file)
            (directory / "input.json").write_text(json.dumps(self.o))
            command = [
                sys.executable,
                "-B",
                str(directory / "run.py"),
                "allocate",
                "--observation",
                str(directory / "input.json"),
                "--output",
                str(directory / "out.json"),
            ]
            result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(read(directory / "out.json")["budget"], 128)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_fixed_dev_index_if_available(self):
        root = ROOT.parent.parent / "environments"
        if not root.exists():
            self.skipTest("Optional environment integration is not installed")
        index = dev_index(root, self.c)
        self.assertEqual(len(index), 204)
        self.assertTrue(all(len(x["question_sha256"]) == 64 for x in index))

    def test_probe_interrupt_resume_with_mock_model(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        import run

        index, _ = self.paired()
        import hashlib

        for row in index:
            row["question_sha256"] = hashlib.sha256(b"analytic question").hexdigest()
        calls = []

        def loader(root, domain):
            rows = [
                dict(
                    id=x["id"],
                    domain=domain,
                    level=x["level"],
                    package={"question": "analytic question"},
                )
                for x in index
                if x["domain"] == domain
            ]

            class Env:
                def __init__(self, model, **kwargs):
                    self.model = model

                def collect_verify_response(self, row, *, condition, seed):
                    if len(calls) == 7:
                        raise RuntimeError("Simulated connection interruption")
                    calls.append((row["id"], condition))
                    return dict(
                        domain=domain,
                        question_id=row["id"],
                        level=row["level"],
                        model="analytic-test",
                        condition=condition,
                        seed=seed,
                        status="validated",
                        raw_accepted=True,
                        accepted=True,
                        synthetic_test_label=True,
                    )

            package = SimpleNamespace(
                **{k: Env for k in ("JobShopEnv", "InventoryEnv", "SOCPEnv", "TSPEnv")}
            )
            return (
                package,
                SimpleNamespace(HTTPModel=lambda *args: None),
                SimpleNamespace(dev_set=lambda: rows),
            )

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            registry = directory / "registry.json"
            registry.write_text(
                json.dumps(
                    {
                        key: []
                        for key in (
                            "protected_question_sha256",
                            "protected_normalized_surface_sha256",
                            "protected_numeric_sequence_sha256",
                            "protected_artifact_sha256",
                        )
                    }
                )
            )
            args = SimpleNamespace(
                output=str(directory / "measurement"),
                environments=str(directory),
                round=0,
                model="analytic-test",
                checkpoint="analytic-test",
                socp_registry=str(registry),
                base_url="http://unused",
            )
            with (
                patch.object(run, "dev_index", return_value=index),
                patch.object(run, "load_environment", loader),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(RuntimeError):
                    run.probe(args, self.c)
                self.assertFalse((directory / "measurement/decision.json").exists())
                self.assertEqual(len(list((directory / "measurement/records").glob("*.json"))), 7)
                calls.append(("disable simulated failure", ""))
                result = run.probe(args, self.c)
            self.assertEqual(result["budget"], 128)
            self.assertTrue(result["synthetic_test"])
            self.assertEqual(len(list((directory / "measurement/records").glob("*.json"))), 408)
            self.assertEqual(
                len(calls), 409
            )  # 408 actual mock calls plus the failure-disable marker.
            args.output = str(directory / "final_measurement")
            args.round = 15
            args.evaluate_only = True
            with (
                patch.object(run, "dev_index", return_value=index),
                patch.object(run, "load_environment", loader),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                final = run.probe(args, self.c)
            self.assertEqual(final["evaluation_round"], 15)
            self.assertTrue((directory / "final_measurement/observation.json").exists())
            self.assertFalse((directory / "final_measurement/decision.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
