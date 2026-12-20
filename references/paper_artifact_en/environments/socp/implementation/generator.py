from __future__ import annotations

import math
import random
from typing import Any

from .canonical import dot, validate_ir
from .solver import solve


SHAPES = {
    "D1": (2, 0, 2),
    "D2": (3, 1, 3),
    "D3": (4, 1, 3),
    "D4": (5, 2, 4),
}


def _vector(rng: random.Random, n: int, low: float, high: float) -> list[float]:
    return [round(rng.uniform(low, high), 4) for _ in range(n)]


def _nonzero_vector(rng: random.Random, n: int, low: float, high: float) -> list[float]:
    value = _vector(rng, n, low, high)
    if sum(abs(x) for x in value) < 0.5:
        value[0] = 1.0
    return value


def _unit(value: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in value))
    return [round(x / length, 6) for x in value]


def _raw_instance(
    seed: int,
    difficulty: str,
    semantic_variant: str,
    modeling_focus: str,
) -> dict[str, Any]:
    if difficulty not in SHAPES:
        raise ValueError(f"unknown difficulty {difficulty}")
    rng = random.Random(seed)
    n, equality_count, cone_count = SHAPES[difficulty]
    center = _vector(rng, n, -0.65, 0.65)
    c = _nonzero_vector(rng, n, -1.8, 1.8)
    direction = _unit(c)
    radius = round(rng.uniform(2.4, 3.2), 4)

    a_eq: list[list[float]] = []
    b_eq: list[float] = []
    for _ in range(equality_count):
        row = _nonzero_vector(rng, n, -1.2, 1.2)
        a_eq.append(row)
        b_eq.append(round(dot(row, center), 6))

    # Cone 0 is a true bounding Lorentz cone, so both literal and canonical
    # interpretations remain bounded.  Its threshold is a positive constant.
    cones: list[dict[str, Any]] = [
        {
            "B": [[1.0 if i == j else 0.0 for i in range(n)] for j in range(n)],
            "d": [round(-x, 4) for x in center],
            "a": [0.0] * n,
            "beta": radius,
            "role": "bounding_cone",
        }
    ]

    # Cone 1 deliberately makes the sign of t consequential.  Minimizing c^T x
    # favors the negative-t sheet, while the intended convex cone permits only
    # the positive sheet.  This prevents an apparently correct objective from
    # being obtained by silently modeling the nonconvex double cone.
    sensitive_dim = min(3, n)
    sensitive_b = [
        [round(rng.uniform(-0.10, 0.10), 4) for _ in range(n)]
        for _ in range(sensitive_dim)
    ]
    target_y = _vector(rng, sensitive_dim, -0.08, 0.08)
    sensitive_d = [
        round(target_y[j] - dot(sensitive_b[j], center), 6)
        for j in range(sensitive_dim)
    ]
    center_norm = math.sqrt(sum(value * value for value in target_y))
    beta = round(center_norm + 0.35 - dot(direction, center), 6)
    cones.append(
        {
            "B": sensitive_b,
            "d": sensitive_d,
            "a": direction,
            "beta": beta,
            "role": "sign_sensitive_cone",
        }
    )

    for _ in range(2, cone_count):
        q = rng.randint(2, min(4, n + 1))
        matrix = [_vector(rng, n, -0.32, 0.32) for _ in range(q)]
        target_y = _vector(rng, q, -0.25, 0.25)
        offsets = [
            round(target_y[j] - dot(matrix[j], center), 6) for j in range(q)
        ]
        scalar = _vector(rng, n, -0.18, 0.18)
        beta = round(
            math.sqrt(sum(value * value for value in target_y))
            + rng.uniform(0.55, 1.0)
            - dot(scalar, center),
            6,
        )
        cones.append(
            {"B": matrix, "d": offsets, "a": scalar, "beta": beta, "role": "dense_cone"}
        )

    return {
        "schema_version": "socp_semantic_ir_v1",
        "environment_id": "socp_semantic_ambiguity_internalization_v1",
        "seed": seed,
        "difficulty": difficulty,
        "semantic_variant": semantic_variant,
        "modeling_focus": modeling_focus,
        "n": n,
        "c": c,
        "A_eq": a_eq,
        "b_eq": b_eq,
        "cones": cones,
        "construction": {
            "center": center,
            "bounding_radius": radius,
            "external_values_used": False,
        },
    }


def generate_instance(
    seed: int,
    difficulty: str,
    semantic_variant: str,
    modeling_focus: str = "end_to_end",
    *,
    minimum_semantic_gap: float = 0.05,
    max_tries: int = 30,
) -> dict[str, Any]:
    ambiguity_variant = semantic_variant in {
        "free_t_squared",
        "free_t_squared_reversed",
        "visible_links_only",
    }
    for offset in range(max_tries):
        candidate = _raw_instance(
            seed + offset * 104729,
            difficulty,
            semantic_variant,
            modeling_focus,
        )
        report = validate_ir(candidate)
        if not report["valid"]:
            raise AssertionError(report)
        standard = solve(candidate, standard_convex=True)
        literal = solve(candidate, standard_convex=False)
        gap = standard["objective"] - literal["objective"]
        candidate["oracle"] = {
            "canonical_standard_socp": standard,
            "literal_free_t_squared": literal,
            "semantic_objective_gap": gap,
        }
        if not ambiguity_variant or gap >= minimum_semantic_gap:
            return candidate
    raise RuntimeError(
        f"could not construct a semantically discriminating instance after {max_tries} tries"
    )
