"""Independent inventory generation, GA1 assistance, verification and DEV feedback."""

from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import re

try:
    from .implementation import core, guidance, renderer, solver, validate, protected
    from . import raw_execution, surfaces
    from .feedback import estimate
except ImportError:
    from implementation import core, guidance, renderer, solver, validate, protected
    import raw_execution, surfaces
    from feedback import estimate

ROOT = Path(__file__).resolve().parent
REVIEW_KEYS = (
    "needs_are_lower_bounds",
    "surplus_may_remain",
    "directed_costs",
    "transfers_can_be_relayed",
    "no_route_capacities_stated",
    "no_exact_final_stock_requirement",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def math_hash(package):
    instance = package["instance"]
    return digest(
        {
            "domain": "inventory",
            "mathematics": {
                k: instance[k]
                for k in (
                    "locations",
                    "directed_costs",
                    "minimum_inventory_policy",
                    "route_capacity_policy",
                )
            },
        }
    )


def json_safe(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    return value


def json_object(text):
    for match in re.finditer(r"\{", text):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[match.start() :])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    raise ValueError("No JSON object in model response")


class InventoryEnv:
    """Fixed GA1 policy; B is the paired 48-question DEV, with 12 items per level."""

    def __init__(
        self, model, aux_prompt_P=None, test_set_B=None, template_T=None, *, protected_registry=None
    ):
        self.config = json.loads((ROOT / "config.json").read_text())
        self.M = model
        self.P_a = self.config["guidance_strength"]
        self.B = copy.deepcopy(test_set_B)
        self.T = {k: self.config[k] for k in ("system", "user")}
        self.registry = copy.deepcopy(protected_registry)
        self.last_generation_audit = []
        if aux_prompt_P is not None and aux_prompt_P != self.P_a:
            raise ValueError("Use the fixed GA1 guidance policy")
        if template_T is not None and template_T != self.T:
            raise ValueError("Use the configured response template")
        if model is not None and (
            not hasattr(model, "name") or not callable(getattr(model, "complete", None))
        ):
            raise TypeError("model must expose name and complete(messages, sampling, seed)")

    def guidance(self, x):
        return guidance.build_relation_assistance(x.get("package", x), self.P_a)

    def make_messages(self, x):
        p = x.get("package", x)
        plain = self.T["user"].replace("{question}", p["question"])
        return {
            c: [{"role": "system", "content": self.T["system"]}, {"role": "user", "content": text}]
            for c, text in [("no_aux", plain), ("aux", plain + "\n\n" + self.guidance(p))]
        }

    def render_instance(self, specification):
        if self.M is None:
            raise ValueError("Rendering requires a model client")
        spec = copy.deepcopy(specification)
        if spec["domain"] != "inventory" or spec["model"] != self.M.name:
            raise ValueError("Specification domain/model mismatch")
        controls = {k: v for k, v in spec["controls"].items() if k != "expression_profile"}
        allowed = {
            "difficulty",
            "surface_mode",
            "compiler_focus",
            "background_profile_id",
            "required_multi_hop",
            "explicit_balance_sentence",
            "natural_need_wording",
            "exact_need_conflict",
        }
        if set(controls) - allowed:
            raise ValueError("Unsupported generation controls")
        if spec["level"] not in self.config["levels"] or spec["level"] != controls["difficulty"]:
            raise ValueError("Level and difficulty disagree")
        for key, value in [
            ("explicit_balance_sentence", False),
            ("natural_need_wording", True),
            ("exact_need_conflict", False),
        ]:
            if controls.get(key, value) is not value:
                raise ValueError(f"Fixed protocol requires {key}={value}")
            controls[key] = value
        profile = spec["controls"].get("expression_profile", "explicit")
        if profile not in ("explicit", "natural", "business"):
            raise ValueError("Unknown expression profile")
        with protected.registry_scope(self.registry):
            package = core.build_environment_package(seed=spec["seed"], **controls)
            expected_hash = math_hash(package)
            previous = error = None
            for attempt in range(self.config["rewrite_attempts"]):
                messages = renderer.build_rewrite_messages(
                    package,
                    previous_response=previous,
                    previous_failures=[error] if error else None,
                )
                previous = self.M.complete(
                    messages,
                    copy.deepcopy(self.config["rewrite_sampling"]),
                    spec["seed"] + attempt * 13,
                )
                try:
                    updated = core.apply_model_rewrite_to_package(package, previous)
                    if math_hash(updated) != expected_hash:
                        raise AssertionError("Mathematics changed")
                    package = updated
                    break
                except (ValueError, AssertionError) as exc:
                    error = str(exc)
            else:
                raise ValueError(
                    "No valid model language shell within fixed rewrite budget: " + str(error)
                )
        if profile == "business":
            text, audit = surfaces.inventory_native(package)
            prompt = [
                {
                    "role": "system",
                    "content": "Read the word problem and return only JSON with booleans: needs_are_lower_bounds, surplus_may_remain, directed_costs, transfers_can_be_relayed, no_route_capacities_stated, no_exact_final_stock_requirement. Answer false when the text contradicts a claim. Do not solve the problem or give an objective value.",
                },
                {"role": "user", "content": text},
            ]
            reply = self.M.complete(
                prompt, copy.deepcopy(self.config["rewrite_sampling"]), spec["seed"] + 919
            )
            review = json_object(reply)
            if not all(review.get(k) is True for k in REVIEW_KEYS):
                raise ValueError("Business wording did not pass independent model semantic review")
            package["question"] = text
            package["surface_audit"] = dict(
                structural=audit,
                semantic_review=review,
                training_eligible=True,
                review_is_model_based_not_formal_proof=True,
                original_instance_and_oracle_unchanged=True,
            )
        else:
            package = surfaces.transform(package, profile, spec["seed"])
        if math_hash(package) != expected_hash:
            raise AssertionError("Mathematics changed")
        # All consumers of the public question use the same final surface.
        package["question_record"]["question"] = package["question"]
        package["question_record"]["hashes"]["question_sha256"] = hashlib.sha256(
            package["question"].encode()
        ).hexdigest()
        return dict(
            status="prepared",
            id=spec["id"],
            domain="inventory",
            level=spec["level"],
            split=spec["split"],
            spec=spec,
            package=package,
            math_sha256=expected_hash,
            question_sha256=digest(package["question"]),
            messages=self.make_messages(package),
        )

    def solve(self, x):
        p = x.get("package", x)
        return solver.solve_instance(p.get("instance", p))

    def verify(self, x, y, a=None, *, condition="aux", seed=42, model_name=None):
        if x["domain"] != "inventory" or condition not in ("no_aux", "aux"):
            raise ValueError("Invalid task or condition")
        p = x["package"]
        expected = float(p["oracle"]["objective_value"])
        if a is not None and float(a["objective_value"] if isinstance(a, dict) else a) != expected:
            raise ValueError("Reference does not match the instance oracle")
        details = validate.validate_sft_response(
            p["question"],
            y,
            p["instance"],
            p["oracle"],
            execute_code=True,
            timeout=self.config["execution_timeout"],
            tolerance=self.config["objective_tolerance"],
        )
        structured = bool(details.get("strict_correct"))
        raw = raw_execution.grade(y, expected, self.config["execution_timeout"])
        return dict(
            status="validated",
            question_id=x["id"],
            domain="inventory",
            level=x["level"],
            model=model_name or (self.M.name if self.M else "unspecified"),
            condition=condition,
            seed=seed,
            strict_accepted=structured,
            structured_accepted=structured,
            raw_accepted=raw["accepted"],
            accepted=bool(structured and raw["accepted"]),
            response=y,
            raw_execution=raw,
            raw_response_sha256=digest(y),
            postprocessing_repairs=[],
            validation=json_safe(details),
        )

    def collect_verify_response(self, x, *, condition="aux", seed=42):
        if self.M is None:
            raise ValueError("A model client is required")
        if condition not in ("no_aux", "aux"):
            raise ValueError("Invalid condition")
        y = self.M.complete(
            self.make_messages(x)[condition], copy.deepcopy(self.config["sampling"]), seed
        )
        return self.verify(x, y, condition=condition, seed=seed)

    def generate_instance(self, seed, n, p=None):
        if p is None or n < 0 or len(p) != n:
            raise ValueError("Provide n candidate specifications in p")
        result = []
        self.last_generation_audit = []
        for spec in p:
            x = self.render_instance(spec)
            v = self.collect_verify_response(x, seed=seed)
            self.last_generation_audit.append({"instance": x, "validation": v})
            if v["accepted"]:
                result.append((x, v["response"], copy.deepcopy(x["package"]["oracle"])))
        return result

    capability_estimation = estimate

    @staticmethod
    def export_fixed_pool(rows):
        if any(x["domain"] != "inventory" for x in rows):
            raise ValueError("Expected Inventory rows")
        return copy.deepcopy(rows)
