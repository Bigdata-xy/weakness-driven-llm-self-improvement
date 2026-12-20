from __future__ import annotations

import ast
import os
import re
import signal
import subprocess
from pathlib import Path
from typing import Any


OBJECTIVE_MARKER = "__SOCP_SEMANTIC_OBJECTIVE__"
SIZE_MARKER = "__SOCP_SEMANTIC_MODEL_SIZE__"
TBOUND_MARKER = "__SOCP_SEMANTIC_T_BOUNDS__"
DOMAIN_MARKER = "__SOCP_SEMANTIC_ALL_DOMAINS__"


def extract_code(completion: str) -> str | None:
    match = re.search(r"<python>(.*?)</python>", completion, re.DOTALL | re.IGNORECASE)
    if match:
        code = match.group(1).strip()
        nested = re.search(r"```(?:python)?\s*(.*?)```", code, re.DOTALL | re.IGNORECASE)
        return (nested.group(1) if nested else code).strip()
    match = re.search(r"```python\s*(.*?)```", completion, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def instrument(code: str) -> tuple[str, str] | None:
    pattern = re.compile(
        r"^(?P<indent>[ \t]*)(?P<model>[A-Za-z_]\w*)\s*\.\s*optimize\s*\(\s*\)\s*$",
        re.MULTILINE,
    )
    match = pattern.search(code)
    if match is None:
        return None
    indent = match.group("indent")
    model = match.group("model")
    injection = (
        f"\n{indent}try:\n"
        f"{indent}    print('{OBJECTIVE_MARKER}', float({model}.ObjVal))\n"
        f"{indent}    print('{SIZE_MARKER}', int({model}.NumVars), int({model}.NumConstrs), int({model}.NumQConstrs))\n"
        f"{indent}    print('{TBOUND_MARKER}', [(v.VarName, float(v.LB)) for v in {model}.getVars() if v.VarName.lower().startswith('t')])\n"
        f"{indent}    print('{DOMAIN_MARKER}', [(v.VarName, float(v.LB), float(v.UB)) for v in {model}.getVars()])\n"
        f"{indent}except Exception as __socp_audit_error:\n"
        f"{indent}    print('__SOCP_SEMANTIC_AUDIT_ERROR__', repr(__socp_audit_error))"
    )
    return code[: match.end()] + injection + code[match.end() :], model


def _marker_line(stdout: str, marker: str) -> str | None:
    for line in stdout.splitlines():
        if marker in line:
            return line.split(marker, 1)[1].strip()
    return None


def _semantic_evidence(completion: str, variant: str) -> dict[str, bool]:
    lowered = completion.lower()
    nonnegative = bool(
        re.search(r"non[- ]?negative", lowered)
        or re.search(r"t(?:_|\[|\b).*?>=\s*0", lowered)
        or re.search(r"lb\s*=\s*0(?:\.0+)?", lowered)
    )
    double_cone = bool(re.search(r"double[- ]?cone|two[- ]?(?:sheet|branch)|non[- ]?convex", lowered))
    direction = bool(re.search(r"displayed|algebraic|direction|conflict|inconsisten", lowered))
    norm_logic = bool(re.search(r"norm|lorentz|second[- ]order", lowered))
    exhaustive = bool(re.search(r"exhaustive|only (?:the )?(?:listed|printed)|no (?:additional|hidden|further)", lowered))
    required = {
        "free_t_squared": nonnegative and double_cone,
        "free_t_squared_reversed": nonnegative and double_cone and direction,
        "norm_hard_negative": nonnegative and norm_logic,
        "explicit_t_nonnegative_squared": nonnegative,
        "explicit_standard_norm": nonnegative and norm_logic,
        "visible_links_only": nonnegative and double_cone and exhaustive,
    }[variant]
    return {
        "mentions_nonnegative_t": nonnegative,
        "recognizes_double_cone_or_nonconvexity": double_cone,
        "recognizes_direction_conflict": direction,
        "uses_norm_or_lorentz_logic": norm_logic,
        "preserves_exhaustive_visible_links": exhaustive,
        "variant_requirement_pass": required,
    }


def validate_completion(
    completion: str,
    instance: dict[str, Any],
    *,
    python_bin: Path,
    timeout: int = 120,
    objective_tolerance: float = 1e-4,
) -> dict[str, Any]:
    tags = {
        name: bool(re.search(fr"<{name}>.*?</{name}>", completion, re.DOTALL | re.IGNORECASE))
        for name in ("think", "model", "python")
    }
    code = extract_code(completion)
    if code is None:
        return {
            "accepted": False,
            "status": "code_not_extracted",
            "tags": tags,
            "semantic_evidence": _semantic_evidence(completion, instance["semantic_variant"]),
        }
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {
            "accepted": False,
            "status": "syntax_error",
            "syntax_error": str(exc),
            "tags": tags,
            "semantic_evidence": _semantic_evidence(completion, instance["semantic_variant"]),
        }
    instrumented = instrument(code)
    if instrumented is None:
        return {
            "accepted": False,
            "status": "optimize_not_found",
            "tags": tags,
            "semantic_evidence": _semantic_evidence(completion, instance["semantic_variant"]),
        }
    execution_code, model_name = instrumented
    try:
        result = subprocess.run(
            [str(python_bin), "-c", execution_code],
            text=True,
            capture_output=True,
            timeout=timeout,
            start_new_session=True,
            check=False,
        )
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        if exc.pid if hasattr(exc, "pid") else None:
            os.killpg(exc.pid, signal.SIGKILL)
        return {
            "accepted": False,
            "status": "execution_timeout",
            "tags": tags,
            "semantic_evidence": _semantic_evidence(completion, instance["semantic_variant"]),
        }
    objective_line = _marker_line(result.stdout, OBJECTIVE_MARKER)
    observed = float(objective_line.split()[0]) if objective_line else None
    expected = float(instance["oracle"]["canonical_standard_socp"]["objective"])
    relative_error = (
        abs(observed - expected) / max(abs(expected), 1.0) if observed is not None else None
    )
    size_line = _marker_line(result.stdout, SIZE_MARKER)
    size = [int(value) for value in size_line.split()[:3]] if size_line else None
    tbound_line = _marker_line(result.stdout, TBOUND_MARKER)
    try:
        t_bounds = ast.literal_eval(tbound_line) if tbound_line else []
    except (SyntaxError, ValueError):
        t_bounds = []
    domain_line = _marker_line(result.stdout, DOMAIN_MARKER)
    try:
        safe_domains = domain_line.replace("-inf", "-1e309").replace("inf", "1e309") if domain_line else ""
        domains = ast.literal_eval(safe_domains) if safe_domains else []
    except (SyntaxError, ValueError):
        domains = []
    x_domains = [row for row in domains if str(row[0]).lower().startswith("x")]
    y_domains = [row for row in domains if str(row[0]).lower().startswith("y")]
    expected_t = len(instance["cones"])
    expected_x = instance["n"]
    expected_y = sum(len(cone["d"]) for cone in instance["cones"])
    expected_variables = expected_x + expected_y + expected_t
    expected_linear = len(instance["A_eq"]) + sum(len(cone["d"]) + 1 for cone in instance["cones"])
    t_bounds_nonnegative = len(t_bounds) == expected_t and all(float(lb) >= 0 for _, lb in t_bounds)
    explicit_t_constraint = bool(
        re.search(r"(?:addConstr|addLConstr)\s*\([^\n]*(?:t\[|t_|t\d)[^\n]*>=\s*0", code)
    )
    semantic = _semantic_evidence(completion, instance["semantic_variant"])
    gates = {
        "tags_complete": all(tags.values()),
        "execution_success": result.returncode == 0 and not timed_out,
        "objective_present": observed is not None,
        "objective_matches": relative_error is not None and relative_error <= objective_tolerance,
        "qconstr_count_matches": size is not None and size[2] == expected_t,
        "variable_count_matches": size is not None and size[0] == expected_variables,
        "linear_constraint_count_matches": (
            size is not None and size[1] in {expected_linear, expected_linear + expected_t}
        ),
        "primary_domain_unrestricted": len(x_domains) == expected_x
        and all(float(row[1]) <= -1e90 for row in x_domains),
        "vector_auxiliary_domain_unrestricted": len(y_domains) == expected_y
        and all(float(row[1]) <= -1e90 for row in y_domains),
        "threshold_domain_enforced": t_bounds_nonnegative or explicit_t_constraint,
        "semantic_explanation_present": semantic["variant_requirement_pass"],
    }
    return {
        "accepted": all(gates.values()),
        "status": "accepted" if all(gates.values()) else "quality_gate_failed",
        "gates": gates,
        "tags": tags,
        "semantic_evidence": semantic,
        "expected_objective": expected,
        "observed_objective": observed,
        "relative_error": relative_error,
        "model_name": model_name,
        "model_size": size,
        "recognized_domain_counts": {"x": len(x_domains), "y": len(y_domains), "all": len(domains)},
        "x_domains": x_domains,
        "y_domains": y_domains,
        "t_bounds": t_bounds,
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-3000:],
        "stderr_tail": result.stderr[-3000:],
        "code": code,
    }
