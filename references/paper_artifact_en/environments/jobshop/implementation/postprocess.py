#!/usr/bin/env python3
"""Controlled SIRL prose-shell rewrite with immutable mathematical backfill."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

try:
    from .common import canonical_sha256, load_config, text_sha256
    from .renderer import _diversified_script_context, render_question
    from .validate import validate_question_record
except ImportError:
    from common import canonical_sha256, load_config, text_sha256
    from renderer import _diversified_script_context, render_question
    from validate import validate_question_record


SYSTEM_PROMPT = """You rewrite only the prose shells of an operations-research problem.
Return exactly one <rewrite_json>...</rewrite_json> block containing a JSON object.
Keep every requested key exactly once and return a string value for each key.
Preserve the meaning of job precedence, capacity-one shared resources, and minimum makespan.
In machine_capacity, retain the literal word machine or same-machine to match the target domain.
Lexically rewrite every requested value while keeping each value in its original semantic role.
The context value must describe a visibly different manufacturing situation, and at least four
of the five returned values must differ lexically from their corresponding source values.
Do not add digits, identifiers, data rows, machine groups, formulas, variables, Big-M values,
solutions, code, Gurobi instructions, or optimization advice. Do not merge or omit keys."""

USER_TEMPLATE = """Rewrite the JSON prose shells in the requested style.
The mathematical payload is intentionally absent and will be backfilled by a trusted script.

STYLE: {style_profile}
STYLE_DESCRIPTION: {style_description}
EXPOSURE: {exposure_level}
EXPOSURE_REQUIREMENT: {exposure_requirement}
SOURCE_JSON:
{source_json}"""

STYLE_DESCRIPTIONS = {
    "natural_operations": "use natural operations-management prose",
    "resource_first": "emphasize the shared-resource condition without moving JSON keys",
    "sequence_first": "emphasize the within-job sequence without moving JSON keys",
    "formal_specification": "use a concise formal specification style",
    "analyst_brief": "use the tone of an optimization analyst brief",
    "workflow_description": "use workflow-oriented language",
    "scheduling_like": "use terse scheduling-problem language",
}

EXPOSURE_REQUIREMENTS = {
    "EB": "retain explicit nonnegative start times, precedence, binary same-machine ordering, non-overlap, and minimum makespan semantics in natural-language scheduling prose",
}

FORBIDDEN = (
    "gurobi",
    "python",
    "big-m",
    "oracle",
    "source_json",
    "rewrite_json",
)


def rewrite_policy() -> dict[str, Any]:
    return load_config("rewrite_policy.json")


def should_use_sirl_rewrite(exposure_level: str, ordinal: int) -> bool:
    descriptor = rewrite_policy()["levels"][exposure_level]
    return int(ordinal) % 10 < int(descriptor["quota_per_ten"])


def style_profile_for(exposure_level: str, ordinal: int) -> str:
    profiles = rewrite_policy()["style_profiles"]
    offset = {"EB": 0}[exposure_level]
    return str(profiles[(int(ordinal) + offset) % len(profiles)])


def build_sirl_messages(
    source_record: dict[str, Any],
    style_profile: str,
    attempt_index: int = 0,
    previous_failures: list[str] | None = None,
) -> list[dict[str, str]]:
    exposure = source_record["exposure_level"]
    allowed_keys = rewrite_policy()["levels"][exposure]["rewrite_shells"]
    source_shells = {key: source_record["rewrite_shells"][key] for key in allowed_keys}
    retry_requirement = ""
    if attempt_index > 0:
        failure_text = ", ".join(previous_failures or ["the prior rewrite failed validation"])
        retry_requirement = (
            "\nRETRY_REQUIREMENT: The previous JSON was rejected for: "
            + failure_text
            + ". Produce a new JSON, visibly rewrite every requested value, preserve minimum "
            "makespan rather than total completion time, and do not repeat the prior wording."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                style_profile=style_profile,
                style_description=STYLE_DESCRIPTIONS.get(
                    style_profile, "use clear and concise scheduling prose"
                ),
                exposure_level=exposure,
                exposure_requirement=EXPOSURE_REQUIREMENTS[exposure],
                source_json=json.dumps(source_shells, ensure_ascii=False, sort_keys=True),
            )
            + retry_requirement,
        },
    ]


def extract_shell_bundle(raw_text: str) -> dict[str, str] | None:
    match = re.search(r"<rewrite_json>\s*(.*?)\s*</rewrite_json>", raw_text, re.I | re.S)
    candidate = match.group(1).strip() if match else raw_text.strip()
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I | re.S)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        return None
    return {key: item.strip() for key, item in value.items()}


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(cue in lower for cue in cues)


def validate_shell_bundle(
    bundle: dict[str, str] | None, source_record: dict[str, Any]
) -> dict[str, Any]:
    failures: list[str] = []
    exposure = source_record["exposure_level"]
    expected_keys = tuple(rewrite_policy()["levels"][exposure]["rewrite_shells"])
    if bundle is None:
        return {"valid": False, "failures": ["rewrite_json_not_parsed"]}
    if set(bundle) != set(expected_keys):
        failures.append("rewrite_keys_mismatch")
        return {"valid": False, "failures": failures}
    for key, value in bundle.items():
        if not 20 <= len(value) <= 420:
            failures.append(f"shell_length_out_of_range:{key}")
        if re.search("\\d", value):
            failures.append(f"shell_contains_digit:{key}")
        lower = value.lower()
        for cue in FORBIDDEN:
            if cue in lower:
                failures.append(f"shell_contains_forbidden_cue:{key}:{cue}")
        if "\n" in value:
            failures.append(f"shell_contains_newline:{key}")
    changed = sum(
        (
            bundle[key].casefold() != source_record["rewrite_shells"][key].casefold()
            for key in expected_keys
        )
    )
    context_changed = (
        bundle["context"].casefold() != source_record["rewrite_shells"]["context"].casefold()
    )
    if not context_changed:
        failures.append("background_context_not_rewritten")
    if changed < 4:
        failures.append("fewer_than_four_shells_changed")
    precedence = bundle["precedence"]
    if not _has_any(
        precedence,
        (
            "start time",
            "start-time",
            "starting time",
            "precedence",
            "predecessor",
            "successor",
            "sequence",
        ),
    ):
        failures.append("EB_start_and_precedence_semantics_missing")
    capacity = bundle["machine_capacity"]
    if not _has_any(
        capacity,
        (
            "same machine",
            "same-machine",
            "shared",
            "capacity",
            "resource",
            "overlap",
            "one at a time",
            "conflict pair",
            "operation pair",
            "pair set",
            "machine group",
            "sequencing",
            "disjunction",
            "exclusive",
        ),
    ):
        failures.append("capacity_semantics_missing")
    if exposure == "EB" and (not _has_any(capacity, ("machine", "same-machine"))):
        failures.append("EB_machine_terminology_missing")
    operation_intro = bundle["operation_intro"]
    if not _has_any(
        operation_intro,
        (
            "data",
            "table",
            "parameter",
            "instance",
            "input",
            "specified",
            "provided",
            "below",
            "following",
            "list",
        ),
    ):
        failures.append("operation_intro_semantics_missing")
    objective = bundle["objective"]
    if not _has_any(objective, ("makespan", "maximum completion", "all operations finish")):
        failures.append("makespan_semantics_missing")
    if not _has_any(objective, ("minimize", "minimum", "smallest", "earliest")):
        failures.append("minimization_semantics_missing")
    return {
        "valid": not failures,
        "failures": failures,
        "changed_shells": changed,
        "context_changed": context_changed,
        "shell_bundle_sha256": canonical_sha256(bundle),
    }


def apply_rewrite_attempts(
    source_record: dict[str, Any],
    instance: dict[str, Any],
    raw_attempts: list[dict[str, Any]],
    selected_for_sirl: bool = True,
    style_profile: str | None = None,
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    accepted: dict[str, str] | None = None
    if selected_for_sirl:
        for index, attempt in enumerate(raw_attempts):
            candidate = extract_shell_bundle(str(attempt.get("raw_text", "")))
            validation = validate_shell_bundle(candidate, source_record)
            attempts.append(
                {
                    **{key: value for key, value in attempt.items() if key != "raw_text"},
                    "attempt_index": index,
                    "raw_text": str(attempt.get("raw_text", "")),
                    "extracted_shells": candidate,
                    "validation": validation,
                }
            )
            if attempt.get("status") == "completed" and validation["valid"]:
                accepted = candidate
                break
    fallback = bool(selected_for_sirl and accepted is None)
    shell_overrides = dict(accepted or {})
    if accepted is not None:
        # Formal data keeps the model-authored context verbatim. Scripted
        # diversification is diagnostic-only and formal generation rejects it.
        shell_overrides["context"] = accepted["context"]
    else:
        shell_overrides["context"] = _diversified_script_context(
            instance,
            source_record["exposure_level"],
            source_record["rewrite_shells"]["context"],
        )
    updated = render_question(
        instance,
        exposure_level=source_record["exposure_level"],
        order_profile_id=source_record["order_profile_id"],
        shell_overrides=shell_overrides,
        surface_variant_id=int(source_record["surface_variant_id"]),
        identity_profile_id=source_record["operation_identity_profile_id"],
    )
    immutable_matches = source_record["immutable_payloads"] == updated["immutable_payloads"]
    updated["renderer"].update(
        {
            "rewrite_mode": (
                "sirl_controlled_shells"
                if accepted is not None
                else "script_anchor_fallback" if fallback else "script_anchor_by_quota"
            ),
            "selected_for_sirl": selected_for_sirl,
            "sirl_rewritten": accepted is not None,
            "fallback_used": fallback,
            "style_profile": style_profile,
            "sirl_attempt_count": len(attempts),
        }
    )
    updated["rewrite"] = {
        "schema_version": "job_shop_controlled_shell_rewrite_v1_1",
        "selected_for_sirl": selected_for_sirl,
        "style_profile": style_profile,
        "source_shells_sha256": canonical_sha256(source_record["rewrite_shells"]),
        "final_shells_sha256": canonical_sha256(updated["rewrite_shells"]),
        "shell_bundle_sha256": canonical_sha256(accepted) if accepted is not None else None,
        "attempts": attempts,
        "fallback_used": fallback,
        "immutable_payloads_sha256": canonical_sha256(updated["immutable_payloads"]),
        "immutable_backfill_matches": immutable_matches,
        "mathematical_payload_exposed_to_rewriter": False,
    }
    validation = validate_question_record(updated)
    validation["immutable_backfill_matches"] = immutable_matches
    validation["valid"] = bool(validation["valid"] and immutable_matches)
    updated["validation"] = validation
    return updated
