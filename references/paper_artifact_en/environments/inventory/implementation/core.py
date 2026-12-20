"""Build immutable instances and accept model-authored prose rewrites."""

from __future__ import annotations
import copy
from typing import Any
from .generator import generate_instance
from .solver import solve_instance
from .renderer import render_question, parse_rewrite_response, audit_rewrite_bundle
from .guidance import audit_relation_assistance
from .validate import validate_instance, validate_solution, validate_question


def build_environment_package(
    seed: int,
    difficulty: str,
    surface_mode: str,
    compiler_focus: str,
    background_profile_id: str | None = None,
    required_multi_hop: bool | None = None,
    explicit_balance_sentence: bool = True,
    natural_need_wording: bool = False,
    exact_need_conflict: bool = False,
) -> dict[str, Any]:
    instance = generate_instance(
        seed, difficulty, surface_mode, compiler_focus, required_multi_hop=required_multi_hop
    )
    instance_validation = validate_instance(instance)
    if not instance_validation["valid"]:
        raise AssertionError(instance_validation["errors"])
    oracle = solve_instance(instance)
    solution_validation = validate_solution(instance, oracle)
    if not solution_validation["valid"]:
        raise AssertionError(solution_validation["errors"])
    question, question_record = render_question(
        instance,
        background_profile_id=background_profile_id,
        explicit_balance_sentence=explicit_balance_sentence,
        natural_need_wording=natural_need_wording,
        exact_need_conflict=exact_need_conflict,
    )
    question_validation = validate_question(question, instance)
    if not question_validation["valid"]:
        raise AssertionError(question_validation["errors"])
    package = {
        "schema_version": "inventory_transshipment_private_package_v1",
        "instance": instance,
        "oracle": oracle,
        "question": question,
        "question_record": question_record,
        "rewrite": {
            "provenance": "script_source",
            "training_eligible": False,
            "reason": "all approved language shells require a real small-model rewrite",
        },
        "instance_validation": instance_validation,
        "solution_validation": solution_validation,
        "surface_validation": question_validation["alignment"],
    }
    assistance_validation = audit_relation_assistance(package)
    if not assistance_validation["valid"]:
        raise AssertionError(assistance_validation["errors"])
    package["assistance_validation"] = assistance_validation
    return package


def apply_model_rewrite_to_package(package: dict[str, Any], response: str) -> dict[str, Any]:
    rewritten_shells = parse_rewrite_response(response)
    source_shells = package["question_record"]["shells"]
    rewrite_validation = audit_rewrite_bundle(source_shells, rewritten_shells)
    if not rewrite_validation["valid"]:
        raise ValueError(rewrite_validation["errors"])
    question, record = render_question(
        package["instance"],
        rewritten_shells,
        background_profile_id=package["question_record"]["background_profile_id"],
        explicit_balance_sentence=package["question_record"].get("explicit_balance_sentence", True),
        natural_need_wording=package["question_record"].get("natural_need_wording", False),
        exact_need_conflict=package["question_record"].get("exact_need_conflict", False),
    )
    question_validation = validate_question(question, package["instance"])
    if not question_validation["valid"]:
        raise ValueError(question_validation["errors"])
    updated = copy.deepcopy(package)
    updated.update(
        {
            "question": question,
            "question_record": record,
            "surface_validation": question_validation["alignment"],
            "rewrite": {
                "provenance": "small_model",
                "training_eligible": True,
                "validation": rewrite_validation,
            },
        }
    )
    return updated
