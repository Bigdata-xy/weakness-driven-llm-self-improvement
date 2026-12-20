"""Functional checks using artificial labels and handwritten solver programs."""

import copy
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from environment import InventoryEnv, math_hash, REVIEW_KEYS
from implementation import (
    canonical,
    core,
    generator,
    guidance,
    protected,
    renderer,
    solver,
    validate,
)
from registry import build_registry
import examples
import raw_execution
import surfaces

ROOT = Path(__file__).resolve().parent


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = examples.instance()
        cls.spec = examples.specification()
        cls.env = InventoryEnv(None)
        cls.response = examples.program(cls.row)
        cls.registry = examples.test_registry()
        cls.dev = examples.dev_set()
        cls.checked = cls.env.verify(cls.row, cls.response)
        assert cls.checked["accepted"], cls.checked["validation"]["errors"]

    def audit(self, summary):
        p = self.row["package"]
        return validate._audit_exact_canonical_model(summary, p["instance"], p["oracle"], 1e-4)

    def test_all_levels_modes_and_defects(self):
        for level in generator.DIFFICULTY_SPECS:
            for mode in sorted(generator.SURFACE_MODES):
                for focus in sorted(generator.FOCUSES):
                    x = generator.generate_instance(123, level, mode, focus)
                    self.assertEqual(x, generator.generate_instance(123, level, mode, focus))
                    self.assertTrue(validate.validate_instance(x)["valid"])
                    self.assertEqual(len(x["locations"]), 4 + int(level[1]))
                    self.assertTrue(
                        validate.validate_solution(x, solver.solve_instance(x))["valid"]
                    )

    def test_routing_classes_and_override(self):
        for multi in (False, True):
            x = generator.generate_instance(
                123, "D2", "P0_combined_inventory_rows", "F0_minimum_inventory_slack", multi
            )
            self.assertEqual(solver.solve_instance(x)["multi_hop_required"], multi)
        with self.assertRaises(ValueError):
            generator.generate_instance(
                123, "D2", "P0_combined_inventory_rows", "F4_multi_hop_leg_accounting", False
            )

    def test_generation_attempt_limit(self):
        with patch.object(
            generator, "solve_instance", return_value={"multi_hop_required": False}
        ) as solve:
            with self.assertRaises(RuntimeError):
                generator.generate_instance(
                    123, "D0", "P0_combined_inventory_rows", "F4_multi_hop_leg_accounting"
                )
            self.assertEqual(solve.call_count, 256)

    def test_invalid_instances(self):
        for mutation in ("cost", "duplicate", "missing", "inventory", "policy"):
            x = copy.deepcopy(self.row["package"]["instance"])
            if mutation == "cost":
                x["directed_costs"][0]["unit_cost"] = -1
            if mutation == "duplicate":
                x["directed_costs"].append(x["directed_costs"][0])
            if mutation == "missing":
                x["directed_costs"].pop()
            if mutation == "inventory":
                x["locations"][0]["current_inventory"] = -1
            if mutation == "policy":
                x["minimum_inventory_policy"] = "equality"
            self.assertFalse(validate.validate_instance(x)["valid"])

    def test_all_dev_oracles_and_hashes(self):
        self.assertEqual(len(self.dev), 48)
        for row in self.dev:
            p = row["package"]
            a = solver.solve_instance(p["instance"])
            self.assertTrue(validate.validate_solution(p["instance"], p["oracle"])["valid"])
            self.assertEqual(a["objective_value"], p["oracle"]["objective_value"])
            self.assertEqual(a["parameter_sha256"], p["instance"]["metadata"]["parameter_sha256"])

    def test_dev_messages_and_composition(self):
        for level in self.env.config["levels"]:
            self.assertEqual(sum(x["level"] == level for x in self.dev), 12)
        for row in self.dev:
            pair = self.env.make_messages(row)
            self.assertEqual(pair["aux"][0], pair["no_aux"][0])
            self.assertEqual(
                pair["aux"][1]["content"],
                pair["no_aux"][1]["content"] + "\n\n" + self.env.guidance(row),
            )

    def test_guidance_routing_and_answer_independence(self):
        x = copy.deepcopy(self.row)
        original = self.env.guidance(x)
        x["package"]["oracle"]["objective_value"] = -1000
        self.assertEqual(original, self.env.guidance(x))
        for focus in generator.FOCUSES:
            x["package"]["instance"]["compiler_focus"] = focus
            text = self.env.guidance(x)
            self.assertIn(guidance.FOCUS_DESCRIPTION[focus], text)
            self.assertIn("current[i] + sum_j flow[j,i] - sum_j flow[i,j] >= minimum[i]", text)
        self.assertNotIn("optimal cost is", original)

    def test_render_repeatable_and_math_unchanged(self):
        x = examples.instance()
        self.assertEqual(x, self.row)
        self.assertEqual(math_hash(x["package"]), x["math_sha256"])
        self.assertEqual(x["package"]["question"], x["package"]["question_record"]["question"])
        self.assertEqual(x["package"]["rewrite"]["provenance"], "small_model")

    def test_explicit_natural_and_business(self):
        hashes = []
        for profile in ("explicit", "natural", "business"):
            model = examples.ScriptedModel(
                [examples.rewrite_response(), examples.semantic_review()]
            )
            env = InventoryEnv(model, protected_registry=self.registry)
            x = env.render_instance(examples.specification(profile=profile))
            hashes.append(x["math_sha256"])
            if profile == "business":
                self.assertEqual(len(model.calls), 2)
                self.assertEqual(model.calls[-1]["seed"], 100001 + 919)
                self.assertTrue(
                    x["package"]["surface_audit"]["review_is_model_based_not_formal_proof"]
                )
            else:
                self.assertEqual(len(model.calls), 1)
        self.assertEqual(len(set(hashes)), 1)

    def test_business_semantic_review_rejects(self):
        for value in ({}, {k: False for k in REVIEW_KEYS}, {k: 1 for k in REVIEW_KEYS}):
            model = examples.ScriptedModel([examples.rewrite_response(), json.dumps(value)])
            with self.assertRaisesRegex(ValueError, "semantic review"):
                InventoryEnv(model, protected_registry=self.registry).render_instance(
                    examples.specification(profile="business")
                )

    def test_rewrite_retry_and_budget(self):
        model = examples.ScriptedModel(["invalid", examples.rewrite_response()])
        InventoryEnv(model, protected_registry=self.registry).render_instance(self.spec)
        self.assertEqual([c["seed"] for c in model.calls], [100001, 100014])
        self.assertIn(
            "YOUR PREVIOUS OUTPUT WAS REJECTED", model.calls[1]["messages"][-1]["content"]
        )
        model = examples.ScriptedModel(["invalid", "invalid"])
        with self.assertRaisesRegex(ValueError, "rewrite budget"):
            InventoryEnv(model, protected_registry=self.registry).render_instance(self.spec)
        self.assertEqual(len(model.calls), 2)

    def test_rewrite_parser(self):
        text = json.dumps(examples.SHELLS)
        for body in (text, text[1:-1]):
            self.assertEqual(
                renderer.parse_rewrite_response("<rewrite_json>" + body + "</rewrite_json>"),
                examples.SHELLS,
            )
        for body in (text[:-1], text[1:], "{}"):
            with self.assertRaises(ValueError):
                renderer.parse_rewrite_response("<rewrite_json>" + body + "</rewrite_json>")

    def test_shell_validation(self):
        source = self.row["package"]["question_record"]["shells"]
        for mutation in ("digit", "short", "unchanged", "semantics"):
            shells = copy.deepcopy(examples.SHELLS)
            if mutation == "digit":
                shells["context"] += " 42"
            if mutation == "short":
                shells["context"] = "Short."
            if mutation == "unchanged":
                shells = source
            if mutation == "semantics":
                shells["convention"] = (
                    "Ordinary wording with no discussion of the governing inventory and transport rules."
                )
            self.assertFalse(renderer.audit_rewrite_bundle(source, shells)["valid"])

    def test_registry_hashes_and_context(self):
        q = self.row["package"]["question"]
        registry = build_registry([{"id": "item", "question": q}])
        with protected.registry_scope(registry):
            self.assertFalse(protected.audit_protected_separation(q)["valid"])
            with protected.registry_scope(self.registry):
                self.assertTrue(protected.audit_protected_separation(q)["valid"])
            self.assertFalse(protected.audit_protected_separation(q.upper())["valid"])
        with self.assertRaises(ValueError):
            protected.audit_protected_separation(q)
        with self.assertRaises(ValueError):
            build_registry([])

    def test_generation_protection_rejects(self):
        registry = build_registry([{"question": self.row["package"]["question"]}])
        with self.assertRaises((ValueError, AssertionError)):
            InventoryEnv(
                examples.ScriptedModel([examples.rewrite_response()] * 2),
                protected_registry=registry,
            ).render_instance(self.spec)

    def test_identity_and_invalid_controls(self):
        with self.assertRaises(ValueError):
            InventoryEnv(None, aux_prompt_P="unsupported")
        with self.assertRaises(ValueError):
            InventoryEnv(None, template_T={})
        with self.assertRaises(ValueError):
            InventoryEnv(examples.ScriptedModel([])).render_instance(self.spec)
        for key, value in [("model", "wrong"), ("domain", "wrong"), ("level", "D9")]:
            s = copy.deepcopy(self.spec)
            s[key] = value
            with self.assertRaises(ValueError):
                InventoryEnv(
                    examples.ScriptedModel([]), protected_registry=self.registry
                ).render_instance(s)
        for key, value in [
            ("extra", 1),
            ("expression_profile", "wrong"),
            ("exact_need_conflict", True),
        ]:
            s = copy.deepcopy(self.spec)
            s["controls"][key] = value
            with self.assertRaises(ValueError):
                InventoryEnv(
                    examples.ScriptedModel([]), protected_registry=self.registry
                ).render_instance(s)

    def test_gurobi_matches_independent_oracle_all_levels(self):
        for level in self.env.config["levels"]:
            row = next(x for x in self.dev if x["level"] == level)
            v = self.env.verify(row, examples.program(row))
            self.assertTrue(v["accepted"], v["validation"]["errors"])

    def test_integer_flow_implementation(self):
        y = self.response.replace("GRB.CONTINUOUS", "GRB.INTEGER")
        self.assertTrue(self.env.verify(self.row, y)["accepted"])

    def test_one_based_variable_names(self):
        y = self.response.replace(
            "for i in locations:",
            'for i, j in arcs:\n    flow[i,j].VarName = f"flow[{i+1},{j+1}]"\nfor i in locations:',
        )
        v = self.env.verify(self.row, y)
        self.assertTrue(v["accepted"], v["validation"]["errors"])

    def test_equivalent_reversed_inequalities(self):
        s = copy.deepcopy(self.checked["validation"]["execution"]["summary"])
        for row in s["constraints"]:
            row["sense"] = "<" if row["sense"] == ">" else ">"
            row["rhs"] = -row["rhs"]
            for t in row["terms"]:
                t["coefficient"] = -t["coefficient"]
        self.assertTrue(self.audit(s)["valid"])

    def test_wrong_balance_and_equality(self):
        for mutation in ("equality", "rhs", "direction", "scaled"):
            s = copy.deepcopy(self.checked["validation"]["execution"]["summary"])
            row = s["constraints"][0]
            if mutation == "equality":
                row["sense"] = "="
            if mutation == "rhs":
                row["rhs"] += 1
            if mutation == "direction":
                row["terms"][0]["coefficient"] *= -1
            if mutation == "scaled":
                row["rhs"] *= 2
                for t in row["terms"]:
                    t["coefficient"] *= 2
            self.assertFalse(self.audit(s)["valid"])

    def test_wrong_directed_cost_and_negative_bounds(self):
        for key, value in [("objective", 10000), ("lb", -1), ("type", "B")]:
            s = copy.deepcopy(self.checked["validation"]["execution"]["summary"])
            s["variables"][0][key] = value
            self.assertFalse(self.audit(s)["valid"])

    def test_extra_or_missing_variables_rejected(self):
        s = copy.deepcopy(self.checked["validation"]["execution"]["summary"])
        s["variables"].append(dict(name="helper", type="C", value=0, lb=0, objective=0))
        s["num_vars"] += 1
        self.assertFalse(self.audit(s)["valid"])
        s = copy.deepcopy(self.checked["validation"]["execution"]["summary"])
        s["variables"].pop()
        s["num_vars"] -= 1
        self.assertFalse(self.audit(s)["valid"])

    def test_raw_and_joint_acceptance(self):
        obj = self.row["package"]["oracle"]["objective_value"]
        y = f'<think>Done.</think><model>Done.</model><python>print("Just print the best solution:", {obj})</python>'
        v = self.env.verify(self.row, y)
        self.assertTrue(v["raw_accepted"])
        self.assertFalse(v["accepted"])
        self.assertEqual(self.checked["response"], self.response)
        self.assertEqual(self.checked["postprocessing_repairs"], [])

    def test_missing_tags_private_leak_and_warnings(self):
        for y in (
            self.response.replace("<think>", ""),
            self.response.replace("<think>", "<think>private guidance"),
        ):
            self.assertFalse(self.env.verify(self.row, y)["accepted"])
        y = self.response.replace("nonnegative", "positive")
        self.assertTrue(self.env.verify(self.row, y)["accepted"])

    def test_errors_and_timeout(self):
        for y in ("no code", '<python>raise RuntimeError("test")</python>'):
            self.assertFalse(self.env.verify(self.row, y)["accepted"])
        env = InventoryEnv(None)
        env.config["execution_timeout"] = 0.1
        y = '<think>Wait.</think><model>Wait.</model><python>print("wait",flush=True)\nwhile True: pass</python>'
        v = env.verify(self.row, y)
        self.assertFalse(v["accepted"])
        json.dumps(v)
        self.assertEqual(v["validation"]["execution"]["status"], "timeout")

    def test_reference_mismatch_and_tolerance(self):
        with self.assertRaises(ValueError):
            self.env.verify(self.row, self.response, -1)
        self.assertTrue(raw_execution.objective_matches(10, 10.00099, 1e-4))
        self.assertFalse(raw_execution.objective_matches(10, 10.00101, 1e-4))

    def test_collect_exact_payload(self):
        model = examples.ScriptedModel([self.response])
        env = InventoryEnv(model)
        self.assertTrue(env.collect_verify_response(self.row)["accepted"])
        self.assertEqual(
            model.calls,
            [
                dict(
                    model=examples.MODEL,
                    messages=env.make_messages(self.row)["aux"],
                    seed=42,
                    **env.config["sampling"],
                )
            ],
        )

    def test_generate_accept_reject(self):
        for response, count in ((self.response, 1), ("no code", 0)):
            env = InventoryEnv(
                examples.ScriptedModel([examples.rewrite_response(), response]),
                protected_registry=self.registry,
            )
            self.assertEqual(len(env.generate_instance(42, 1, [self.spec])), count)
            self.assertEqual(len(env.last_generation_audit), 1)
        with self.assertRaises(ValueError):
            self.env.generate_instance(42, 1, [])

    def test_analytic_statistics(self):
        v = InventoryEnv(None, test_set_B=self.dev).capability_estimation(examples.observations())
        self.assertEqual(v["raw_p1"], 0.5)
        self.assertEqual(v["aux_p1"], 0.75)
        self.assertEqual(v["by_level"]["D0"]["no_aux_joint_p1"], 0.25)

    def test_probe_pairing_seed_and_identity(self):
        env = InventoryEnv(None, test_set_B=self.dev)
        for mutation in ("missing", "duplicate", "seed", "level", "model"):
            r = examples.observations()
            if mutation == "missing":
                r.pop()
            if mutation == "duplicate":
                r[0] = r[1]
            if mutation == "seed":
                r[0]["seed"] = 43
            if mutation == "level":
                r[0]["level"] = "D9"
            if mutation == "model":
                r[0]["model"] = "wrong"
            with self.assertRaises(ValueError):
                env.capability_estimation(r)

    def test_probe_collection(self):
        env = InventoryEnv(None, test_set_B=self.dev)
        records = examples.observations()
        bykey = {(v["question_id"], v["condition"]): v for v in records}
        with patch.object(
            env,
            "collect_verify_response",
            side_effect=lambda x, condition, seed: bykey[x["id"], condition],
        ) as fn:
            self.assertEqual(env.capability_estimation()["aux_p1"], 0.75)
            self.assertEqual(fn.call_count, 96)

    def test_fixed_pool_copy(self):
        rows = [self.row]
        result = self.env.export_fixed_pool(rows)
        result[0]["id"] = "changed"
        self.assertNotEqual(rows, result)

    def test_probe_cli_no_synthetic_fallback(self):
        p = subprocess.run(
            [sys.executable, str(ROOT / "run.py"), "probe"], capture_output=True, text=True
        )
        self.assertNotEqual(p.returncode, 0)

    def test_http_generate_cli(self):
        responses = iter([examples.rewrite_response(), self.response])
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(request)
                body = json.dumps(
                    dict(model=examples.MODEL, choices=[{"message": {"content": next(responses)}}])
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                registry = Path(tmp) / "registry.json"
                registry.write_text(json.dumps(self.registry))
                output = Path(tmp) / "result.json"
                p = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "run.py"),
                        "generate",
                        "--base-url",
                        f"http://127.0.0.1:{server.server_port}",
                        "--model",
                        examples.MODEL,
                        "--registry",
                        str(registry),
                        "--output",
                        str(output),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(json.loads(output.read_text())["accepted_count"], 1)
                self.assertEqual([r["seed"] for r in requests], [100001, 42])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
