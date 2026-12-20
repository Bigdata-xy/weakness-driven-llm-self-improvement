#!/usr/bin/env python3
"""Strict instance, oracle, question, and student-trajectory validation."""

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
    from .canonical import (
        ENVIRONMENT_ID,
        ENVIRONMENT_VERSION,
        SCHEMA_VERSION,
        build_canonical_ir,
    )
    from .renderer import audit_question_surface
except ImportError:
    from canonical import ENVIRONMENT_ID, ENVIRONMENT_VERSION, SCHEMA_VERSION, build_canonical_ir
    from renderer import audit_question_surface


DIFFICULTIES = {"D0", "D1", "D2", "D3"}
SURFACE_MODES = {"P0_combined_inventory_rows", "P1_separate_inventory_and_need_rows"}
FOCUSES = {
    "F0_minimum_inventory_slack",
    "F1_node_balance_direction",
    "F2_directed_cost_orientation",
    "F3_complete_arc_domain",
    "F4_multi_hop_leg_accounting",
    "F5_index_cost_consistency",
    "F6_integrated_transshipment_compilation",
}
_EXEC_MARKER = "__ITSFT_EXECUTION_SUMMARY__"


def validate_instance(instance: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    required = {
        "schema_version",
        "environment_id",
        "environment_version",
        "instance_id",
        "seed",
        "difficulty",
        "surface_mode",
        "compiler_focus",
        "locations",
        "directed_costs",
        "route_capacity_policy",
        "minimum_inventory_policy",
        "metadata",
    }
    missing = sorted(required - set(instance))
    if missing:
        return {"valid": False, "errors": [f"missing keys: {missing}"]}
    if instance["schema_version"] != SCHEMA_VERSION:
        errors.append("wrong schema_version")
    if instance["environment_id"] != ENVIRONMENT_ID:
        errors.append("wrong environment_id")
    if instance["environment_version"] != ENVIRONMENT_VERSION:
        errors.append("wrong environment_version")
    if instance["difficulty"] not in DIFFICULTIES:
        errors.append("invalid difficulty")
    if instance["surface_mode"] not in SURFACE_MODES:
        errors.append("invalid surface mode")
    if instance["compiler_focus"] not in FOCUSES:
        errors.append("invalid compiler focus")
    if instance["route_capacity_policy"] != "unbounded":
        errors.append("route capacities must be unbounded")
    if instance["minimum_inventory_policy"] != "lower_bound_surplus_may_remain":
        errors.append("minimum inventory policy must preserve surplus")
    locations = instance.get("locations")
    if not isinstance(locations, list) or not 4 <= len(locations) <= 7:
        errors.append("locations must contain four through seven entries")
        return {"valid": False, "errors": errors}
    ids = [row.get("location_id") for row in locations]
    if ids != list(range(len(locations))):
        errors.append("location IDs must be contiguous and zero-based")
    for row in locations:
        if not isinstance(row.get("current_inventory"), int) or not 0 <= row["current_inventory"] <= 500:
            errors.append(f"invalid current inventory at location {row.get('location_id')}")
        if not isinstance(row.get("minimum_inventory"), int) or not 0 <= row["minimum_inventory"] <= 500:
            errors.append(f"invalid minimum inventory at location {row.get('location_id')}")
    costs = instance.get("directed_costs")
    expected_arcs = {(i, j) for i in range(len(locations)) for j in range(len(locations)) if i != j}
    observed_arcs: set[tuple[int, int]] = set()
    if not isinstance(costs, list):
        errors.append("directed_costs must be a list")
        costs = []
    for row in costs:
        arc = (row.get("source"), row.get("destination"))
        if arc in observed_arcs:
            errors.append(f"duplicate directed arc: {arc}")
        observed_arcs.add(arc)  # type: ignore[arg-type]
        if not isinstance(row.get("unit_cost"), int) or not 1 <= row["unit_cost"] <= 50:
            errors.append(f"invalid unit cost on arc {arc}")
    if observed_arcs != expected_arcs:
        errors.append("directed cost table is not the complete ordered-pair domain")
    if not errors:
        ir = build_canonical_ir(instance)
        if ir["total_current"] <= ir["total_minimum"]:
            errors.append("total current inventory must strictly exceed total minimum")
        if not ir["deficit"] or not ir["surplus"]:
            errors.append("instance must contain both deficit and surplus locations")
        if instance["metadata"].get("parameter_sha256") != ir["parameter_sha256"]:
            errors.append("parameter_sha256 mismatch")
        if instance["metadata"].get("total_slack") != ir["total_slack"]:
            errors.append("total_slack metadata mismatch")
    return {"valid": not errors, "errors": errors}


def validate_solution(instance: dict[str, Any], oracle: dict[str, Any], tolerance: float = 1.0e-7) -> dict[str, Any]:
    errors = list(validate_instance(instance)["errors"])
    ir = build_canonical_ir(instance)
    if oracle.get("instance_id") != instance.get("instance_id"):
        errors.append("oracle instance_id mismatch")
    if oracle.get("parameter_sha256") != ir["parameter_sha256"]:
        errors.append("oracle parameter_sha256 mismatch")
    if oracle.get("status") != "OPTIMAL":
        errors.append("oracle status is not OPTIMAL")
    flows = {(row["source"], row["destination"]): float(row["amount"]) for row in oracle.get("transfers", [])}
    if any(arc not in ir["arc_cost"] or amount < -tolerance for arc, amount in flows.items()):
        errors.append("oracle contains an invalid transfer")
    recomputed_objective = sum(ir["arc_cost"][arc] * amount for arc, amount in flows.items())
    if not math.isclose(recomputed_objective, float(oracle.get("objective_value", math.nan)), rel_tol=tolerance, abs_tol=tolerance):
        errors.append("oracle objective does not equal directed leg costs")
    final: dict[int, float] = {}
    for index in ir["location_ids"]:
        incoming = sum(amount for (source, destination), amount in flows.items() if destination == index)
        outgoing = sum(amount for (source, destination), amount in flows.items() if source == index)
        final[index] = ir["current_inventory"][index] + incoming - outgoing
        if final[index] + tolerance < ir["minimum_inventory"][index]:
            errors.append(f"oracle violates minimum inventory at location {index}")
    recorded_final = {int(key): float(value) for key, value in oracle.get("final_inventory", {}).items()}
    if set(recorded_final) != set(final) or any(
        not math.isclose(final[index], recorded_final[index], rel_tol=tolerance, abs_tol=tolerance)
        for index in final
    ):
        errors.append("oracle final-inventory ledger mismatch")
    return {"valid": not errors, "errors": errors}


def validate_question(question: str, instance: dict[str, Any]) -> dict[str, Any]:
    alignment = audit_question_surface(question, instance)
    errors = list(alignment["errors"])
    lower = question.lower()
    for forbidden in ("oracle", "optimal transfer plan", "reference implementation"):
        if forbidden in lower:
            errors.append(f"question leaked private material: {forbidden}")
    return {"valid": not errors, "errors": errors, "alignment": alignment}


def extract_tag(response: str, tag: str) -> str | None:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", response, re.I | re.S)
    return match.group(1).strip() if match else None


def extract_python(response: str) -> str | None:
    tagged = extract_tag(response, "python")
    if tagged is not None:
        fenced = re.search(r"```(?:python)?\s*(.*?)```", tagged, re.I | re.S)
        return (fenced.group(1) if fenced else tagged).strip()
    fenced = re.search(r"```python\s*(.*?)```", response, re.I | re.S)
    return fenced.group(1).strip() if fenced else None


def _instrumented_code(code: str) -> str:
    inspector = f'''
import json as __itsft_json
try:
    __itsft_model = globals().get("model")
    if __itsft_model is None:
        for __itsft_candidate in list(globals().values()):
            if hasattr(__itsft_candidate, "getVars") and hasattr(__itsft_candidate, "getConstrs"):
                __itsft_model = __itsft_candidate
                break
    if __itsft_model is None:
        raise RuntimeError("no optimized Gurobi model object found")
    __itsft_vars = []
    for __itsft_v in __itsft_model.getVars():
        __itsft_vars.append({{
            "name": __itsft_v.VarName,
            "type": __itsft_v.VType,
            "value": float(__itsft_v.X),
            "lb": float(__itsft_v.LB),
            "objective": float(__itsft_v.Obj),
        }})
    __itsft_constraints = []
    for __itsft_c in __itsft_model.getConstrs():
        __itsft_row = __itsft_model.getRow(__itsft_c)
        __itsft_terms = []
        for __itsft_k in range(__itsft_row.size()):
            __itsft_terms.append({{
                "variable": __itsft_row.getVar(__itsft_k).VarName,
                "coefficient": float(__itsft_row.getCoeff(__itsft_k)),
            }})
        __itsft_constraints.append({{
            "name": __itsft_c.ConstrName,
            "sense": __itsft_c.Sense,
            "rhs": float(__itsft_c.RHS),
            "terms": __itsft_terms,
        }})
    __itsft_payload = {{
        "status": int(__itsft_model.Status),
        "objective": float(__itsft_model.ObjVal),
        "model_sense": int(__itsft_model.ModelSense),
        "num_vars": int(__itsft_model.NumVars),
        "num_constraints": int(__itsft_model.NumConstrs),
        "variables": __itsft_vars,
        "constraints": __itsft_constraints,
    }}
    print("{_EXEC_MARKER}" + __itsft_json.dumps(__itsft_payload, sort_keys=True))
except Exception as __itsft_exc:
    print("{_EXEC_MARKER}" + __itsft_json.dumps({{"inspection_error": repr(__itsft_exc)}}, sort_keys=True))
'''
    return code.rstrip() + "\n" + inspector


def _execute_code(code: str, timeout: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="itsft_validate_") as temp_dir:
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
    summary = None
    if summaries:
        try:
            summary = json.loads(summaries[-1])
        except json.JSONDecodeError:
            pass
    return {
        "status": "completed" if completed.returncode == 0 else "execution_error",
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "summary": summary,
    }


def _raw_numeric_pair(name: str) -> tuple[int, int] | None:
    numbers = [int(value) for value in re.findall(r"\d+", name)]
    return (numbers[-2], numbers[-1]) if len(numbers) >= 2 else None


def _map_flow_variables(
    variables: list[dict[str, Any]], n: int
) -> tuple[dict[str, tuple[int, int]], list[str]]:
    errors: list[str] = []
    expected_zero = {(i, j) for i in range(n) for j in range(n) if i != j}
    expected_one = {(i + 1, j + 1) for i, j in expected_zero}
    raw = {str(row["name"]): _raw_numeric_pair(str(row["name"])) for row in variables}
    pairs = {pair for pair in raw.values() if pair is not None}
    if pairs == expected_zero:
        offset = 0
    elif pairs == expected_one:
        offset = 1
    else:
        return {}, ["flow variable names do not form the complete zero- or one-based ordered-pair domain"]
    mapping: dict[str, tuple[int, int]] = {}
    for row in variables:
        name = str(row["name"])
        pair = raw[name]
        if pair is None:
            errors.append(f"non-flow variable in exact canonical model: {name}")
            continue
        arc = (pair[0] - offset, pair[1] - offset)
        if arc in mapping.values():
            errors.append(f"duplicate flow arc mapping: {arc}")
        mapping[name] = arc
        if row.get("type") not in {"C", "I"}:
            errors.append(f"flow variable has invalid type: {name}={row.get('type')}")
        if float(row.get("lb", -math.inf)) < -1.0e-9:
            errors.append(f"flow variable permits negative transfers: {name}")
    if set(mapping.values()) != expected_zero:
        errors.append("mapped flow variables do not cover every directed arc exactly once")
    return mapping, errors


def _constraint_signature(
    row: dict[str, Any], mapping: dict[str, tuple[int, int]]
) -> tuple[dict[tuple[int, int], float], float] | None:
    sense = row.get("sense")
    if sense == "=":
        return None
    multiplier = 1.0 if sense == ">" else -1.0 if sense == "<" else math.nan
    if not math.isfinite(multiplier):
        return None
    coefficients = {arc: 0.0 for arc in mapping.values()}
    for term in row.get("terms", []):
        name = str(term["variable"])
        if name not in mapping:
            return None
        coefficients[mapping[name]] += multiplier * float(term["coefficient"])
    return coefficients, multiplier * float(row["rhs"])


def _audit_exact_canonical_model(
    summary: dict[str, Any], instance: dict[str, Any], oracle: dict[str, Any], tolerance: float
) -> dict[str, Any]:
    errors: list[str] = []
    ir = build_canonical_ir(instance)
    variables = summary.get("variables", [])
    constraints = summary.get("constraints", [])
    expected_var_count = ir["counts"]["expected_flow_variables"]
    expected_constr_count = ir["counts"]["expected_balance_constraints"]
    if int(summary.get("model_sense", 0)) != 1:
        errors.append("candidate objective is not minimization")
    if int(summary.get("num_vars", -1)) != expected_var_count:
        errors.append(f"candidate variable count is not canonical: expected {expected_var_count}")
    if int(summary.get("num_constraints", -1)) != expected_constr_count:
        errors.append(f"candidate constraint count is not canonical: expected {expected_constr_count}")
    mapping, mapping_errors = _map_flow_variables(variables, ir["counts"]["locations"])
    errors.extend(mapping_errors)
    if not mapping:
        return {"valid": False, "errors": errors, "flows": {}}
    for row in variables:
        name = str(row["name"])
        if name not in mapping:
            # _map_flow_variables has already recorded this as a non-flow
            # variable.  Keep auditing the candidate and reject it normally;
            # an extra helper/derived variable must never crash a batch run.
            continue
        arc = mapping[name]
        expected_cost = float(ir["arc_cost"][arc])
        if not math.isclose(float(row.get("objective", math.nan)), expected_cost, rel_tol=0.0, abs_tol=tolerance):
            errors.append(f"objective coefficient has wrong directed cost on arc {arc}")
    unmatched_locations = set(ir["location_ids"])
    for row in constraints:
        signature = _constraint_signature(row, mapping)
        if signature is None:
            errors.append(f"constraint is equality, malformed, or contains a non-flow variable: {row.get('name')}")
            continue
        coefficients, rhs = signature
        matches = []
        for location in unmatched_locations:
            expected = {
                arc: (1.0 if arc[1] == location else -1.0 if arc[0] == location else 0.0)
                for arc in coefficients
            }
            expected_rhs = float(ir["minimum_inventory"][location] - ir["current_inventory"][location])
            if all(math.isclose(coefficients[arc], expected[arc], rel_tol=0.0, abs_tol=tolerance) for arc in coefficients) and math.isclose(rhs, expected_rhs, rel_tol=0.0, abs_tol=tolerance):
                matches.append(location)
        if len(matches) != 1:
            errors.append(f"constraint does not match exactly one canonical lower-bound balance: {row.get('name')}")
        else:
            unmatched_locations.remove(matches[0])
    if unmatched_locations:
        errors.append(f"missing canonical balances for locations: {sorted(unmatched_locations)}")
    flows = {
        mapping[str(row["name"])]: float(row["value"])
        for row in variables
        if str(row["name"]) in mapping
    }
    for arc, amount in flows.items():
        if amount < -tolerance:
            errors.append(f"negative optimized transfer on arc {arc}")
    objective = sum(ir["arc_cost"][arc] * amount for arc, amount in flows.items())
    if not math.isclose(objective, float(summary.get("objective", math.nan)), rel_tol=tolerance, abs_tol=tolerance):
        errors.append("reported model objective differs from reconstructed directed-leg cost")
    if not math.isclose(objective, float(oracle["objective_value"]), rel_tol=tolerance, abs_tol=tolerance):
        errors.append(f"objective mismatch: actual={objective}, oracle={oracle['objective_value']}")
    final_inventory: dict[int, float] = {}
    for location in ir["location_ids"]:
        incoming = sum(amount for arc, amount in flows.items() if arc[1] == location)
        outgoing = sum(amount for arc, amount in flows.items() if arc[0] == location)
        final_inventory[location] = ir["current_inventory"][location] + incoming - outgoing
        if final_inventory[location] + tolerance < ir["minimum_inventory"][location]:
            errors.append(f"optimized flow violates minimum inventory at location {location}")
    return {"valid": not errors, "errors": errors, "flows": flows, "final_inventory": final_inventory}


def validate_sft_response(
    question: str,
    response: str,
    instance: dict[str, Any],
    oracle: dict[str, Any],
    *,
    execute_code: bool = False,
    timeout: int = 60,
    tolerance: float = 1.0e-4,
) -> dict[str, Any]:
    format_errors: list[str] = []
    semantic_errors: list[str] = []
    canonical_errors: list[str] = []
    warnings: list[str] = []
    if not validate_instance(instance)["valid"]:
        semantic_errors.append("invalid instance supplied to response validator")
    for tag in ("think", "model", "python"):
        if extract_tag(response, tag) is None:
            format_errors.append(f"missing {tag} tag")
    code = extract_python(response)
    lower_response = response.lower()
    for cue in ("answer-free relation ledger", "private guidance", "oracle objective", "reference implementation"):
        if cue in lower_response:
            semantic_errors.append(f"private generation material leaked into response: {cue}")
    model_text = extract_tag(response, "model") or ""
    for cue in ("nonnegative", "directed", "incoming", "outgoing", "minimum"):
        if cue not in model_text.lower():
            warnings.append(f"model section missing semantic cue: {cue}")
    execution = None
    canonical_audit = None
    if execute_code and code is not None:
        execution = _execute_code(code, timeout)
        if execution["status"] != "completed":
            semantic_errors.append(f"candidate execution failed: {execution['status']}")
        summary = execution.get("summary")
        if not isinstance(summary, dict) or "objective" not in summary:
            semantic_errors.append("candidate model inspection failed")
        else:
            canonical_audit = _audit_exact_canonical_model(summary, instance, oracle, tolerance)
            canonical_errors.extend(canonical_audit["errors"])
    elif execute_code:
        semantic_errors.append("candidate code is unavailable")
    format_correct = not format_errors
    execution_success = bool(execution and execution.get("returncode") == 0)
    canonical_conformant = bool(canonical_audit and canonical_audit["valid"])
    strict_correct = bool(
        execute_code
        and format_correct
        and execution_success
        and canonical_conformant
        and not semantic_errors
    )
    return {
        "valid": strict_correct if execute_code else format_correct,
        "strict_correct": strict_correct if execute_code else None,
        "format_correct": format_correct,
        "execution_success": execution_success if execute_code else None,
        "canonical_conformant": canonical_conformant if execute_code else None,
        "errors": format_errors + semantic_errors + canonical_errors,
        "format_errors": format_errors,
        "semantic_errors": semantic_errors,
        "canonical_errors": canonical_errors,
        "warnings": warnings,
        "execution": execution,
        "canonical_audit": canonical_audit,
    }
