from __future__ import annotations

import math
from typing import Any


SEMANTIC_VARIANTS = {
    "free_t_squared",
    "free_t_squared_reversed",
    "norm_hard_negative",
    "explicit_t_nonnegative_squared",
    "explicit_standard_norm",
    "visible_links_only",
}

MODELING_FOCUSES = {
    "semantic_reconciliation",
    "variable_domains",
    "affine_signs",
    "auxiliary_coverage",
    "cone_grouping",
    "dimension_indexing",
    "objective_and_status",
    "response_completeness",
    "scalable_execution",
    "end_to_end",
}


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def validate_ir(instance: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    n = instance.get("n")
    if not isinstance(n, int) or n < 2:
        errors.append("n must be an integer >= 2")
        n = 0
    if instance.get("semantic_variant") not in SEMANTIC_VARIANTS:
        errors.append("unknown semantic_variant")
    if instance.get("modeling_focus") not in MODELING_FOCUSES:
        errors.append("unknown modeling_focus")
    if len(instance.get("c", [])) != n:
        errors.append("objective dimension mismatch")
    if len(instance.get("A_eq", [])) != len(instance.get("b_eq", [])):
        errors.append("equality count mismatch")
    for row in instance.get("A_eq", []):
        if len(row) != n:
            errors.append("equality row dimension mismatch")
    cones = instance.get("cones", [])
    if len(cones) < 2:
        errors.append("at least two cones are required")
    for cone_index, cone in enumerate(cones):
        matrix = cone.get("B", [])
        offsets = cone.get("d", [])
        if not matrix or len(matrix) != len(offsets):
            errors.append(f"cone {cone_index} vector dimension mismatch")
        if any(len(row) != n for row in matrix):
            errors.append(f"cone {cone_index} matrix width mismatch")
        if len(cone.get("a", [])) != n:
            errors.append(f"cone {cone_index} scalar-link dimension mismatch")
        if not math.isfinite(float(cone.get("beta", math.nan))):
            errors.append(f"cone {cone_index} beta is not finite")
    return {
        "valid": not errors,
        "errors": errors,
        "primary_variables": n,
        "equality_constraints": len(instance.get("A_eq", [])),
        "cone_count": len(cones),
        "cone_dimensions": [len(cone.get("d", [])) for cone in cones],
        "auxiliary_vector_variables": sum(len(cone.get("d", [])) for cone in cones),
        "threshold_variables": len(cones),
    }
