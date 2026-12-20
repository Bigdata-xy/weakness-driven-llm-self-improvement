"""Generic generation facade with immutable mathematical backfill."""

from __future__ import annotations
import copy
from typing import Any
from .canonical import build_canonical_ir
from .generator import generate_instance, ENVIRONMENT_ID, ENVIRONMENT_VERSION
from .guidance import build_private_guidance
from .postprocess import (
    apply_rewrite_attempts,
    should_use_sirl_rewrite,
    style_profile_for,
    rewrite_policy,
)
from .protected import audit_question, audit_instance_id
from .renderer import render_question
from .solver import solve_instance
from .validate import validate_instance, validate_solution, validate_question_record


def build_generation_package(
    seed: int,
    difficulty: str = "D0",
    exposure_level: str = "EB",
    guidance_strength: str = "G3",
    failure_mode: str | None = None,
    order_profile_id: str | None = None,
    surface_ordinal: int = 0,
    conflict_mode: str = "P0_machine_groups",
    compiler_focus: str = "F0_precedence_only_negative_control",
    implementation_profile_id: str | None = None,
    failure_focus: str | None = None,
    identity_profile_id: str | None = "I0_canonical_zero_based",
) -> dict[str, Any]:
    instance = generate_instance(
        seed=seed, difficulty=difficulty, conflict_mode=conflict_mode, compiler_focus=compiler_focus
    )
    instance_validation = validate_instance(instance)
    if not instance_validation["valid"]:
        raise ValueError("invalid generated instance: " + "; ".join(instance_validation["errors"]))
    canonical_ir = build_canonical_ir(instance)
    oracle = solve_instance(instance)
    solution_validation = validate_solution(instance, oracle)
    if not solution_validation["valid"]:
        raise ValueError("invalid oracle: " + "; ".join(solution_validation["errors"]))
    question_record = render_question(
        instance,
        exposure_level=exposure_level,
        order_profile_id=order_profile_id,
        identity_profile_id=identity_profile_id,
    )
    question_validation = validate_question_record(question_record)
    if not question_validation["valid"]:
        raise ValueError("invalid question: " + "; ".join(question_validation["errors"]))
    question_audit = audit_question(question_record["question"])
    instance_audit = audit_instance_id(instance["instance_id"])
    if not question_audit["safe"] or not instance_audit["safe"]:
        raise ValueError("generated package overlaps protected evidence")
    private_guidance = build_private_guidance(
        canonical_ir,
        strength=guidance_strength,
        failure_mode=failure_mode,
        implementation_profile_id=implementation_profile_id,
        question_record=question_record,
        failure_focus=failure_focus,
        compiler_focus=compiler_focus,
    )
    return {
        "schema_version": "job_shop_relation_distillation_package_v1_8",
        "environment_id": ENVIRONMENT_ID,
        "environment_version": ENVIRONMENT_VERSION,
        "instance": instance,
        "canonical_ir": canonical_ir,
        "oracle": oracle,
        "question": question_record["question"],
        "question_record": question_record,
        "private_guidance": private_guidance,
        "curriculum_cell": {
            "D": difficulty,
            "E": exposure_level,
            "G": guidance_strength,
            "P": conflict_mode,
        },
        "generation_controls": {
            "I": question_record["operation_identity_profile_id"],
            "C": private_guidance["implementation_profile_id"],
            "F": compiler_focus,
            "previous_failure": failure_mode,
            "curriculum_axes": False,
        },
        "rewrite_plan": {
            "selected_for_sirl": should_use_sirl_rewrite(exposure_level, surface_ordinal),
            "style_profile": style_profile_for(exposure_level, surface_ordinal),
            "policy": rewrite_policy()["levels"][exposure_level],
            "mathematical_payload_exposed_to_rewriter": False,
        },
        "protected_audit": {"question": question_audit, "instance_id": instance_audit},
        "training_input_contract": "Serialize only the official system message, question_record.question as the user message, and the model's own format-correct and semantically validated response as the assistant message. Remove private_guidance, Canonical IR, oracle, diagnostics, curriculum metadata and reference utilities. Record Canonical conformance separately. Accept a trajectory only when code execution, objective equality, exact variable/binary/constraint counts and leakage checks all pass.",
    }


def apply_model_rewrite_to_package(
    package: dict[str, Any], raw_attempts: list[dict[str, Any]], style_profile: str | None = None
) -> dict[str, Any]:
    """Apply a small-model prose rewrite while preserving script-owned mathematics."""
    updated_record = apply_rewrite_attempts(
        package["question_record"],
        package["instance"],
        raw_attempts,
        selected_for_sirl=True,
        style_profile=style_profile or package["rewrite_plan"]["style_profile"],
    )
    if not updated_record["validation"]["valid"]:
        raise ValueError("rewritten question failed validation")
    if not updated_record["renderer"].get("sirl_rewritten"):
        raise ValueError("no valid small-model rewrite was accepted")
    if updated_record.get("rewrite", {}).get("fallback_used"):
        raise ValueError("script fallback is diagnostic-only")
    protected = audit_question(updated_record["question"])
    if not protected["safe"]:
        raise ValueError("rewritten question overlaps protected evidence")
    updated = copy.deepcopy(package)
    updated["question_record"] = updated_record
    updated["question"] = updated_record["question"]
    updated["protected_audit"]["rewritten_question"] = protected
    return updated
