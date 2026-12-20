#!/usr/bin/env python3
"""Instance, oracle, question and candidate-response validation."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    from .canonical import build_canonical_ir
    from .common import load_config, operation_key, parse_operation_key, text_sha256
except ImportError:
    from canonical import build_canonical_ir
    from common import load_config, operation_key, parse_operation_key, text_sha256


ENVIRONMENT_ID = "job_shop_precedence_machine_disjunction_sft"
ENVIRONMENT_VERSION = "1.8.0"
CONFLICT_MODES = {
    "P0_machine_groups",
    "P1_explicit_pairs",
    "P2_hybrid_consistent",
    "P3_prose_pairs",
    "P4_narrative_pairs",
    "P5_machine_groups",
}
MACHINE_GROUP_MODES = {"P0_machine_groups", "P5_machine_groups"}
MACHINE_VISIBLE_MODES = MACHINE_GROUP_MODES | {"P2_hybrid_consistent"}
EXPLICIT_ONLY_MODES = {
    "P1_explicit_pairs",
    "P3_prose_pairs",
    "P4_narrative_pairs",
}
FIXED_BIG_M_MODES = {
    "P3_prose_pairs",
    "P4_narrative_pairs",
    "P5_machine_groups",
}
_EXEC_MARKER = "__JSSFT_EXECUTION_SUMMARY__"


def validate_instance(instance: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    required = {
        "schema_version",
        "environment_id",
        "environment_version",
        "instance_id",
        "difficulty",
        "conflict_mode",
        "compiler_focus",
        "jobs",
        "machine_count",
        "explicit_conflict_pairs",
        "big_m",
        "background_profile_id",
        "metadata",
    }
    missing = sorted(required - set(instance))
    if missing:
        return {"valid": False, "errors": [f"missing keys: {missing}"]}
    if instance["schema_version"] != "job_shop_instance_v2":
        errors.append("wrong schema_version")
    if instance["environment_id"] != ENVIRONMENT_ID:
        errors.append("wrong environment_id")
    if instance["environment_version"] != ENVIRONMENT_VERSION:
        errors.append("wrong environment_version")
    if instance["difficulty"] not in {f"D{i}" for i in range(6)}:
        errors.append("invalid difficulty")
    mode = instance.get("conflict_mode")
    if mode not in CONFLICT_MODES:
        errors.append("invalid conflict_mode")
        return {"valid": False, "errors": errors}
    jobs = instance.get("jobs")
    if not isinstance(jobs, list) or len(jobs) < 2:
        errors.append("jobs must contain at least two entries")
        return {"valid": False, "errors": errors}
    machine_count = instance.get("machine_count")
    expected_machine_minimum = 2 if mode in MACHINE_VISIBLE_MODES else 0
    if not isinstance(machine_count, int) or machine_count < expected_machine_minimum:
        errors.append(f"machine_count must be an integer >= {expected_machine_minimum}")
        return {"valid": False, "errors": errors}
    if mode in EXPLICIT_ONLY_MODES and machine_count != 0:
        errors.append("explicit-only modes must set machine_count to zero")
    seen_keys: set[str] = set()
    used_machines: set[int] = set()
    for expected_job_id, job in enumerate(jobs):
        if job.get("job_id") != expected_job_id:
            errors.append("job IDs must be contiguous and zero-based")
        operations = job.get("operations")
        if not isinstance(operations, list) or len(operations) < 2:
            errors.append(f"job {expected_job_id} must have at least two operations")
            continue
        for expected_operation_id, operation in enumerate(operations):
            if operation.get("operation_id") != expected_operation_id:
                errors.append(
                    f"operation IDs in job {expected_job_id} must be contiguous"
                )
            machine_id = operation.get("machine_id")
            processing_time = operation.get("processing_time")
            if mode in MACHINE_VISIBLE_MODES:
                if not isinstance(machine_id, int) or not 0 <= machine_id < machine_count:
                    errors.append(f"invalid machine for job {expected_job_id}")
                else:
                    used_machines.add(machine_id)
            elif "machine_id" in operation:
                errors.append(f"explicit-only operation must not carry machine_id: job {expected_job_id}")
            if not isinstance(processing_time, int) or processing_time <= 0:
                errors.append(f"invalid processing time for job {expected_job_id}")
            key = operation_key(expected_job_id, expected_operation_id)
            if key in seen_keys:
                errors.append(f"duplicate operation key: {key}")
            seen_keys.add(key)
    if mode in MACHINE_VISIBLE_MODES and used_machines != set(range(machine_count)):
        errors.append("every declared machine must be used")
    explicit_pairs = instance.get("explicit_conflict_pairs")
    if not isinstance(explicit_pairs, list):
        errors.append("explicit_conflict_pairs must be a list")
        explicit_pairs = []
    if mode in MACHINE_GROUP_MODES and explicit_pairs:
        errors.append("machine-group modes must derive conflicts and keep explicit_conflict_pairs empty")
    seen_pairs: set[tuple[str, str]] = set()
    for pair in explicit_pairs:
        first = pair.get("first") if isinstance(pair, dict) else None
        second = pair.get("second") if isinstance(pair, dict) else None
        if first not in seen_keys or second not in seen_keys or first == second:
            errors.append(f"invalid explicit conflict endpoints: {first}|{second}")
            continue
        normalized = tuple(sorted((str(first), str(second))))
        if (first, second) != normalized:
            errors.append(f"explicit pair must use canonical order: {first}|{second}")
        if normalized in seen_pairs:
            errors.append(f"duplicate explicit conflict pair: {first}|{second}")
        seen_pairs.add(normalized)
        for lag_key in ("lag_first_before_second", "lag_second_before_first"):
            if not isinstance(pair.get(lag_key), int) or int(pair[lag_key]) <= 0:
                errors.append(f"invalid directional lag in pair: {first}|{second}")
    zero_conflict_focus = instance.get("compiler_focus") in {
        "F0_precedence_only_negative_control",
        "F5_makespan_completion",
    }
    if mode not in MACHINE_GROUP_MODES and not explicit_pairs and not zero_conflict_focus:
        errors.append("explicit conflict mode requires at least one pair")
    big_m = instance.get("big_m")
    if not isinstance(big_m, int) or big_m <= 0:
        errors.append("big_m must be a positive integer")
    if not errors:
        ir = build_canonical_ir(instance)
        focus_catalog = load_config("compiler_focus_presets.json")["focuses"]
        focus = instance.get("compiler_focus")
        if focus not in focus_catalog:
            errors.append("invalid compiler_focus")
        elif instance["difficulty"] not in focus_catalog[focus]["allowed_difficulties"]:
            errors.append("compiler_focus is not allowed at this difficulty")
        if not ir["conflict_pairs"] and not zero_conflict_focus:
            errors.append("at least one conflict pair is required outside negative controls")
        if ir["conflict_pairs"] and zero_conflict_focus:
            errors.append("negative-control focus must have zero conflict pairs")
        if int(instance["big_m"]) < int(ir["horizon"]):
            errors.append("big_m is smaller than the safe processing-time horizon")
        if mode in FIXED_BIG_M_MODES and int(instance["big_m"]) != 100000:
            errors.append("explicit-scheduling modes must use Big-M value 100000")
        if mode == "P2_hybrid_consistent":
            derived: set[tuple[str, str]] = set()
            for group in ir["machine_groups"].values():
                for first_index, first in enumerate(sorted(group)):
                    for second in sorted(group)[first_index + 1 :]:
                        derived.add((first, second))
            if derived != seen_pairs:
                errors.append("P2 explicit pairs do not equal machine-group pairs")
        if instance["metadata"].get("parameter_sha256") != ir["parameter_sha256"]:
            errors.append("parameter_sha256 mismatch")
        if ir["machine_groups"]:
            resource_load_proxy = max(len(group) for group in ir["machine_groups"].values())
        else:
            degree = {row["key"]: 0 for row in ir["operations"]}
            for pair in ir["conflict_pairs"]:
                degree[pair["first"]] += 1
                degree[pair["second"]] += 1
            resource_load_proxy = max(degree.values()) + 1
        longest_chain = max(len(job["operations"]) for job in jobs)
        complexity_score = round(
            ir["counts"]["operations"]
            + 0.6 * ir["counts"]["conflict_pairs"]
            + 2.0 * longest_chain
            + 1.5 * resource_load_proxy,
            6,
        )
        if not math.isclose(
            float(instance["metadata"].get("complexity_score", float("nan"))),
            complexity_score,
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            errors.append("complexity_score mismatch")
        descriptor = load_config("difficulty_presets.json")["levels"][
            instance["difficulty"]
        ]
        lower, upper = [float(value) for value in descriptor["complexity_score_range"]]
        if not lower <= complexity_score < upper:
            errors.append("complexity_score outside declared D band")
        if ir["counts"]["expected_variables"] >= 2000:
            errors.append("instance exceeds restricted-license variable budget")
        if ir["counts"]["expected_constraints"] >= 2000:
            errors.append("instance exceeds restricted-license constraint budget")
    return {"valid": not errors, "errors": errors}


def _schedule_checks(
    ir: dict[str, Any],
    start_times: dict[str, float],
    objective_value: float,
    tolerance: float,
) -> list[str]:
    errors: list[str] = []
    operation_keys = {row["key"] for row in ir["operations"]}
    if set(start_times) != operation_keys:
        missing = sorted(operation_keys - set(start_times))
        extra = sorted(set(start_times) - operation_keys)
        errors.append(f"start-time keys mismatch; missing={missing}, extra={extra}")
        return errors
    processing = {row["key"]: float(row["processing_time"]) for row in ir["operations"]}
    for key, value in start_times.items():
        if not math.isfinite(float(value)) or float(value) < -tolerance:
            errors.append(f"invalid start time: {key}={value}")
    for arc in ir["precedence_arcs"]:
        if (
            float(start_times[arc["after"]]) + tolerance
            < float(start_times[arc["before"]]) + float(arc["lag"])
        ):
            errors.append(f"precedence violation: {arc['before']}->{arc['after']}")
    for pair in ir["conflict_pairs"]:
        first, second = pair["first"], pair["second"]
        first_before = (
            float(start_times[first]) + float(pair["lag_first_before_second"])
            <= float(start_times[second]) + tolerance
        )
        second_before = (
            float(start_times[second]) + float(pair["lag_second_before_first"])
            <= float(start_times[first]) + tolerance
        )
        if not (first_before or second_before):
            errors.append(f"conflict-pair overlap: {first}|{second}")
    recomputed = max(float(start_times[key]) + processing[key] for key in operation_keys)
    if not math.isclose(
        recomputed,
        float(objective_value),
        rel_tol=tolerance,
        abs_tol=tolerance,
    ):
        errors.append(
            f"makespan mismatch: recomputed={recomputed}, reported={objective_value}"
        )
    return errors


def validate_solution(
    instance: dict[str, Any],
    oracle: dict[str, Any],
    tolerance: float = 1.0e-5,
) -> dict[str, Any]:
    errors = list(validate_instance(instance)["errors"])
    if oracle.get("instance_id") != instance.get("instance_id"):
        errors.append("oracle instance_id mismatch")
    if oracle.get("status") != "OPTIMAL":
        errors.append("oracle status must be OPTIMAL")
    ir = build_canonical_ir(instance)
    if oracle.get("parameter_sha256") != ir["parameter_sha256"]:
        errors.append("oracle parameter_sha256 mismatch")
    starts = oracle.get("start_times")
    objective = oracle.get("objective_value")
    if not isinstance(starts, dict) or not isinstance(objective, (int, float)):
        errors.append("oracle must contain start_times and objective_value")
    else:
        errors.extend(_schedule_checks(ir, starts, float(objective), tolerance))
    expected_stats = ir["counts"]
    stats = oracle.get("model_stats", {})
    if stats.get("variables") != expected_stats["expected_variables"]:
        errors.append("oracle variable count mismatch")
    if stats.get("constraints") != expected_stats["expected_constraints"]:
        errors.append("oracle constraint count mismatch")
    return {"valid": not errors, "errors": errors}


def validate_question_record(record: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    question = record.get("question", "")
    exposure = record.get("exposure_level")
    if exposure not in {"EB"}:
        errors.append("invalid exposure level")
    if not isinstance(question, str) or len(question) < 200:
        errors.append("question is too short")
    if record.get("hashes", {}).get("question_sha256") != text_sha256(question):
        errors.append("question_sha256 mismatch")
    identity = record.get("operation_identity")
    if not isinstance(identity, dict):
        errors.append("operation identity bundle missing")
    else:
        aliases = identity.get("aliases")
        row_order = identity.get("row_order_canonical_keys")
        if not isinstance(aliases, dict) or not aliases:
            errors.append("operation identity aliases missing")
        elif not isinstance(row_order, list) or set(row_order) != set(aliases):
            errors.append("operation identity row order is not a complete bijection")
        else:
            surface_keys = [row.get("surface_key") for row in aliases.values()]
            if any(not isinstance(value, str) or not value for value in surface_keys):
                errors.append("operation identity contains an invalid surface key")
            if len(set(surface_keys)) != len(surface_keys):
                errors.append("operation identity surface keys are not unique")
        if record.get("operation_identity_profile_id") != identity.get("profile_id"):
            errors.append("operation identity profile mismatch")
    lower = question.lower()
    if exposure == "EB":
        cue_groups = {
            "start_time": ("start time", "start-time", "starting time"),
            "binary": ("binary variable", "binary ordering", "binary sequencing", "binary decision"),
            "shared_machine": ("shared machine", "same machine", "same-machine", "common machine"),
            "precedence": ("precedence", "predecessor", "successor", "sequence"),
            "makespan": ("makespan", "latest completion", "maximum completion"),
        }
        for name, cues in cue_groups.items():
            if not any(cue in lower for cue in cues):
                errors.append(f"EB missing scheduling semantic cue: {name}")
    if "oracle" in lower or "optimal makespan is" in lower:
        errors.append("question leaked oracle information")
    if "render_reference_response" in lower:
        errors.append("question leaked reference-response helper")
    return {"valid": not errors, "errors": errors}


def extract_tag(response: str, tag: str) -> str | None:
    match = re.search(
        rf"<{tag}>\s*(.*?)\s*</{tag}>", response, flags=re.IGNORECASE | re.DOTALL
    )
    return match.group(1).strip() if match else None


def extract_python(response: str) -> str | None:
    tagged = extract_tag(response, "python")
    if tagged is not None:
        fenced = re.search(r"```(?:python)?\s*(.*?)```", tagged, re.DOTALL | re.I)
        return fenced.group(1).strip() if fenced else tagged
    fenced = re.search(r"```python\s*(.*?)```", response, re.DOTALL | re.I)
    return fenced.group(1).strip() if fenced else None


def _instrumented_code(code: str) -> str:
    inspector = f"""
import json as __jssft_json
try:
    __jssft_model = globals().get("model")
    if __jssft_model is None:
        for __jssft_candidate in list(globals().values()):
            if hasattr(__jssft_candidate, "getVars") and hasattr(__jssft_candidate, "ModelSense"):
                __jssft_model = __jssft_candidate
                break
    if __jssft_model is None:
        raise RuntimeError("no optimized Gurobi model object found")
    __jssft_vars = []
    for __jssft_v in __jssft_model.getVars():
        __jssft_vars.append({{"name": __jssft_v.VarName, "type": __jssft_v.VType, "value": float(__jssft_v.X), "lb": float(__jssft_v.LB)}})
    __jssft_payload = {{
        "status": int(__jssft_model.Status),
        "objective": float(__jssft_model.ObjVal),
        "model_sense": int(__jssft_model.ModelSense),
        "num_vars": int(__jssft_model.NumVars),
        "num_constraints": int(__jssft_model.NumConstrs),
        "variables": __jssft_vars,
    }}
    print("{_EXEC_MARKER}" + __jssft_json.dumps(__jssft_payload, sort_keys=True))
except Exception as __jssft_exc:
    print("{_EXEC_MARKER}" + __jssft_json.dumps({{"inspection_error": repr(__jssft_exc)}}, sort_keys=True))
"""
    return code.rstrip() + "\n" + inspector


def _execute_code(code: str, timeout: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="jssft_validate_") as temp_dir:
        path = Path(temp_dir) / "candidate.py"
        path.write_text(_instrumented_code(code), encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, str(path)],
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {"status": "timeout", "stdout": exc.stdout or "", "stderr": exc.stderr or ""}
    summaries = [
        line[len(_EXEC_MARKER) :]
        for line in completed.stdout.splitlines()
        if line.startswith(_EXEC_MARKER)
    ]
    summary: dict[str, Any] | None = None
    if summaries:
        try:
            summary = json.loads(summaries[-1])
        except json.JSONDecodeError:
            summary = None
    return {
        "status": "completed" if completed.returncode == 0 else "execution_error",
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "summary": summary,
    }


def _variable_to_operation(
    name: str,
    question_record: dict[str, Any] | None = None,
    numeric_pair_mode: str = "auto",
) -> str | None:
    direct = re.search(r"J(\d+)_O(\d+)", name, flags=re.IGNORECASE)
    if direct:
        return operation_key(int(direct.group(1)), int(direct.group(2)))
    indexed = re.search(
        r"(?:start(?:_time)?|begin|s|x|t)\s*[\[_(]?\s*(\d+)\s*[, _-]\s*(\d+)",
        name,
        flags=re.IGNORECASE,
    )
    if indexed:
        raw_pair = (int(indexed.group(1)), int(indexed.group(2)))
        if question_record and numeric_pair_mode != "canonical":
            aliases = question_record.get("operation_identity", {}).get("aliases", {})
            for canonical_key, row in aliases.items():
                pair = row.get("numeric_pair") if isinstance(row, dict) else None
                if isinstance(pair, list) and len(pair) == 2 and tuple(pair) == raw_pair:
                    return str(canonical_key)
        return operation_key(*raw_pair)
    if question_record:
        aliases = question_record.get("operation_identity", {}).get("aliases", {})
        for canonical_key, row in aliases.items():
            if not isinstance(row, dict):
                continue
            surface_key = row.get("surface_key")
            if isinstance(surface_key, str) and re.search(
                rf"(?<![A-Za-z0-9]){re.escape(surface_key)}(?![A-Za-z0-9])",
                name,
                flags=re.IGNORECASE,
            ):
                return str(canonical_key)
        single_index = re.search(
            r"(?:start(?:_time)?|begin|s|x|t)\s*[\[_(]?\s*(\d+)\s*[\])]?$",
            name,
            flags=re.IGNORECASE,
        )
        if single_index:
            global_id = int(single_index.group(1))
            for canonical_key, row in aliases.items():
                if isinstance(row, dict) and row.get("global_id") == global_id:
                    return str(canonical_key)
    return None


def _mapped_start_times(
    summary: dict[str, Any], question_record: dict[str, Any] | None = None
) -> dict[str, float]:
    numeric_pair_mode = "auto"
    if question_record:
        aliases = question_record.get("operation_identity", {}).get("aliases", {})
        observed_pairs: set[tuple[int, int]] = set()
        for variable in summary.get("variables", []):
            if variable.get("type") == "B":
                continue
            match = re.search(
                r"(?:start(?:_time)?|begin|s|x|t)\s*[\[_(]?\s*(\d+)\s*[, _-]\s*(\d+)",
                str(variable.get("name", "")),
                flags=re.IGNORECASE,
            )
            if match:
                observed_pairs.add((int(match.group(1)), int(match.group(2))))
        canonical_pairs = {
            (int(row["job_id"]), int(row["operation_id"]))
            for row in aliases.values()
            if isinstance(row, dict)
        }
        surface_pairs = {
            tuple(row["numeric_pair"])
            for row in aliases.values()
            if isinstance(row, dict)
            and isinstance(row.get("numeric_pair"), list)
            and len(row["numeric_pair"]) == 2
        }
        if observed_pairs and observed_pairs == canonical_pairs:
            numeric_pair_mode = "canonical"
        elif observed_pairs and observed_pairs == surface_pairs:
            numeric_pair_mode = "surface"
    mapped: dict[str, float] = {}
    for variable in summary.get("variables", []):
        if variable.get("type") == "B":
            continue
        key = _variable_to_operation(
            str(variable.get("name", "")),
            question_record=question_record,
            numeric_pair_mode=numeric_pair_mode,
        )
        if key is not None:
            mapped[key] = float(variable["value"])
    return mapped


def validate_sft_response(
    question: str,
    response: str,
    instance: dict[str, Any],
    oracle: dict[str, Any] | None = None,
    execute_code: bool = False,
    timeout: int = 60,
    tolerance: float = 1.0e-4,
    question_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    format_errors: list[str] = []
    semantic_errors: list[str] = []
    canonical_errors: list[str] = []
    warnings: list[str] = []
    response_lower = response.lower()
    if re.search(r"\b(?:guidance|assistance|oracle|reference code)\b", response_lower):
        semantic_errors.append("private generation material leaked into assistant response")
    if not validate_instance(instance)["valid"]:
        semantic_errors.append("invalid instance supplied to response validator")
    think = extract_tag(response, "think")
    model_text = extract_tag(response, "model")
    code = extract_python(response)
    if think is None:
        format_errors.append("missing think tag")
    if model_text is None:
        format_errors.append("missing model tag")
    if code is None:
        format_errors.append("missing python tag or Python code fence")
    if model_text is not None:
        lower_model = model_text.lower()
        for cue in ("precedence", "makespan", "binary", "same machine"):
            if cue not in lower_model:
                warnings.append(f"model section missing English cue: {cue}")
    execution: dict[str, Any] | None = None
    execution_success = False
    objective_correct = False
    schedule_correct = False
    canonical_conformant: bool | None = None
    if code is not None:
        lower_code = code.lower()
        for cue in ("gurobipy", "grb.minimize", "grb.binary", "model.optimize"):
            if cue not in lower_code:
                warnings.append(f"code missing lexical cue: {cue}")
        if "just print the best solution:" not in lower_code:
            warnings.append("preferred objective output marker missing")
        if execute_code:
            execution = _execute_code(code, timeout)
            if execution["status"] != "completed":
                semantic_errors.append(f"candidate execution failed: {execution['status']}")
            summary = execution.get("summary")
            if not isinstance(summary, dict) or "objective" not in summary:
                semantic_errors.append("candidate model inspection failed")
            else:
                execution_success = bool(execution.get("returncode") == 0)
                ir = build_canonical_ir(instance)
                if int(summary.get("model_sense", 0)) != 1:
                    semantic_errors.append("candidate objective is not minimization")
                binary_count = sum(
                    variable.get("type") == "B" for variable in summary.get("variables", [])
                )
                if binary_count != len(ir["conflict_pairs"]):
                    canonical_errors.append(
                        "candidate binary-variable count differs from exact conflict-pair count"
                    )
                if int(summary.get("num_vars", 0)) != ir["counts"]["expected_variables"]:
                    canonical_errors.append(
                        "candidate variable count differs from exact canonical count"
                    )
                if int(summary.get("num_constraints", 0)) != ir["counts"]["expected_constraints"]:
                    canonical_errors.append(
                        "candidate constraint count differs from exact canonical count"
                    )
                expected_objective = float(
                    (oracle or {}).get("objective_value", float("nan"))
                )
                actual_objective = float(summary["objective"])
                if not math.isfinite(expected_objective):
                    semantic_errors.append("oracle objective missing")
                elif not math.isclose(
                    actual_objective,
                    expected_objective,
                    rel_tol=tolerance,
                    abs_tol=tolerance,
                ):
                    semantic_errors.append(
                        f"objective mismatch: actual={actual_objective}, oracle={expected_objective}"
                    )
                else:
                    objective_correct = True
                starts = _mapped_start_times(summary, question_record=question_record)
                schedule_errors = _schedule_checks(
                    ir, starts, actual_objective, tolerance
                )
                if schedule_errors:
                    semantic_errors.extend(f"schedule:{error}" for error in schedule_errors)
                else:
                    schedule_correct = True
                canonical_conformant = not canonical_errors
    format_correct = not format_errors
    semantic_correct: bool | None = None
    if execute_code:
        semantic_correct = bool(
            execution_success
            and objective_correct
            and schedule_correct
            and not semantic_errors
        )
    training_acceptable: bool | None = (
        bool(format_correct and semantic_correct) if execute_code else None
    )
    strict_correct: bool | None = (
        bool(training_acceptable and canonical_conformant) if execute_code else None
    )
    errors = format_errors + semantic_errors + canonical_errors
    return {
        "valid": strict_correct if execute_code else format_correct,
        "format_correct": format_correct,
        "semantic_correct": semantic_correct,
        "canonical_conformant": canonical_conformant,
        "training_acceptable": training_acceptable,
        "strict_correct": strict_correct,
        "execution_success": execution_success if execute_code else None,
        "objective_correct": objective_correct if execute_code else None,
        "schedule_correct": schedule_correct if execute_code else None,
        "strict_schedule_valid": schedule_correct if execute_code else None,
        "errors": errors,
        "format_errors": format_errors,
        "semantic_errors": semantic_errors,
        "canonical_errors": canonical_errors,
        "warnings": warnings,
        "components": {
            "think_present": think is not None,
            "model_present": model_text is not None,
            "python_present": code is not None,
        },
        "execution": execution,
    }
