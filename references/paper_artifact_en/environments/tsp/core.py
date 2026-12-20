#!/usr/bin/env python3
"""Deterministic TSP generation, exact oracles, rendering, and guidance."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from typing import Any


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_matrix(matrix: list[list[int]]) -> None:
    n = len(matrix)
    if n < 3 or any(len(row) != n for row in matrix):
        raise ValueError("cost matrix must be square with at least three cities")
    for i in range(n):
        if matrix[i][i] != 0:
            raise ValueError("diagonal costs must be zero")
        for j in range(n):
            if i != j and (not isinstance(matrix[i][j], int) or matrix[i][j] <= 0):
                raise ValueError("off-diagonal costs must be positive integers")
            if matrix[i][j] != matrix[j][i]:
                raise ValueError("v1 environment requires a symmetric cost matrix")


def parse_symmetric_cost_matrix(question: str) -> tuple[list[str], list[list[int]]]:
    """Recover a row-major 4--6 city matrix from a constrained numeric format.

    In this input format all city labels are 1--6 or letters and every travel
    cost is an integer in [10, 100]. Tokens >=10 are therefore exactly the
    row-major off-diagonal costs. The symmetry check rejects partial questions
    and accidental token counts.
    """
    costs = [
        int(token)
        for token in re.findall(r"\b\d+\b", question)
        if int(token) >= 10
    ]
    matches = [n for n in (4, 5, 6) if len(costs) == n * (n - 1)]
    if len(matches) != 1:
        raise ValueError(
            f"question has {len(costs)} candidate cost tokens; expected 12, 20, or 30"
        )
    n = matches[0]
    matrix = [[0 for _ in range(n)] for _ in range(n)]
    offset = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            matrix[i][j] = costs[offset]
            offset += 1
    validate_matrix(matrix)
    return [str(i + 1) for i in range(n)], matrix


def _cycles(permutation: tuple[int, ...]) -> list[list[int]]:
    seen: set[int] = set()
    cycles: list[list[int]] = []
    for start in range(len(permutation)):
        if start in seen:
            continue
        cycle: list[int] = []
        node = start
        while node not in seen:
            seen.add(node)
            cycle.append(node)
            node = permutation[node]
        cycles.append(cycle)
    return cycles


def solve_tsp_exact(matrix: list[list[int]]) -> dict[str, Any]:
    """Exact closed Hamiltonian tour with city zero fixed as the start."""
    validate_matrix(matrix)
    n = len(matrix)
    best_value: int | None = None
    best_route: tuple[int, ...] | None = None
    for suffix in itertools.permutations(range(1, n)):
        route = (0, *suffix)
        value = sum(matrix[route[k]][route[(k + 1) % n]] for k in range(n))
        if best_value is None or value < best_value:
            best_value = value
            best_route = route
    assert best_value is not None and best_route is not None
    return {
        "objective": best_value,
        "route": [*best_route, best_route[0]],
    }


def solve_cycle_cover_exact(matrix: list[list[int]]) -> dict[str, Any]:
    """Exact assignment relaxation with self arcs forbidden."""
    validate_matrix(matrix)
    n = len(matrix)
    best_value: int | None = None
    best_permutation: tuple[int, ...] | None = None
    for permutation in itertools.permutations(range(n)):
        if any(i == permutation[i] for i in range(n)):
            continue
        value = sum(matrix[i][permutation[i]] for i in range(n))
        if best_value is None or value < best_value:
            best_value = value
            best_permutation = permutation
    assert best_value is not None and best_permutation is not None
    return {
        "objective": best_value,
        "permutation": list(best_permutation),
        "cycles": _cycles(best_permutation),
    }


def build_canonical_ir(
    instance_id: str,
    cities: list[str],
    matrix: list[list[int]],
) -> dict[str, Any]:
    validate_matrix(matrix)
    if len(cities) != len(matrix) or len(set(cities)) != len(cities):
        raise ValueError("city identities must be unique and match the matrix")
    tsp = solve_tsp_exact(matrix)
    cover = solve_cycle_cover_exact(matrix)
    n = len(cities)
    gap = (tsp["objective"] - cover["objective"]) / tsp["objective"]
    return {
        "schema_version": "tsp_canonical_ir_v1",
        "instance_id": instance_id,
        "cities": cities,
        "city_count": n,
        "depot": cities[0],
        "symmetric": True,
        "matrix": matrix,
        "directed_arcs": [
            {"from": cities[i], "to": cities[j], "cost": matrix[i][j]}
            for i in range(n)
            for j in range(n)
            if i != j
        ],
        "oracle": tsp,
        "cycle_cover_oracle": cover,
        "relative_subtour_gap": gap,
        "expected_mtz": {
            "binary_arc_variables": n * (n - 1),
            "order_variables_non_depot": n - 1,
            "degree_constraints": 2 * n,
            "mtz_constraints": (n - 1) * (n - 2),
        },
    }


BACKGROUNDS = (
    "a regional courier company planning one closed delivery circuit",
    "a sales representative arranging one closed tour through client cities",
    "a logistics coordinator routing one vehicle through distribution centers",
    "a field engineer planning one inspection circuit through service locations",
)

LOCATION_TERMS = ("City", "Location", "Site", "Warehouse")


def city_labels(seed: int, n: int) -> list[str]:
    palettes = (
        [str(i + 1) for i in range(n)],
        [chr(ord("A") + i) for i in range(n)],
        [chr(ord("E") + i) for i in range(n)],
    )
    return palettes[seed % len(palettes)]


def render_question(ir: dict[str, Any], surface_seed: int) -> str:
    rng = random.Random(surface_seed)
    cities = list(ir["cities"])
    matrix = ir["matrix"]
    background = rng.choice(BACKGROUNDS)
    term = rng.choice(LOCATION_TERMS)
    lead = (
        f"Consider {background}. The locations are "
        + ", ".join(f"{term} {city}" for city in cities[:-1])
        + f", and {term} {cities[-1]}. The traveler may begin at any location, must visit "
        "every city exactly once, and must finally return to the starting city. The goal "
        "is to minimize the total travel cost of this single closed circuit. Travel cost "
        "may represent distance, fuel, tolls, labor time, or a combined operating expense."
    )
    rows: list[str] = []
    style = surface_seed % 3
    if style in (0, 1):
        for i, city in enumerate(cities):
            entries = [
                f"{term} {cities[j]} costs {matrix[i][j]} units"
                for j in range(len(cities))
                if j != i
            ]
            prefix = "- " if style == 1 else ""
            rows.append(
                prefix
                + f"From {term} {city}, travel to "
                + ", ".join(entries[:-1])
                + f", and {entries[-1]}."
            )
    else:
        for i in range(len(cities)):
            for j in range(i + 1, len(cities)):
                rows.append(
                    f"- {term} {cities[i]} to {term} {cities[j]}: "
                    f"{matrix[i][j]} units in either direction."
                )
    tail = (
        "Using these complete pairwise costs, determine the minimum total travel cost "
        "for one route that visits all cities exactly once and returns to its starting city."
    )
    return lead + "\n\nThe complete travel costs are:\n" + "\n".join(rows) + "\n\n" + tail


def generate_instance(
    seed: int,
    n: int,
    *,
    min_gap: float = 0.02,
    max_gap: float = 0.62,
    require_disconnected_cover: bool = True,
    failure_focus: str = "F3_subtour_elimination",
) -> dict[str, Any]:
    if n not in {4, 5, 6}:
        raise ValueError("v1 generation supports 4, 5, or 6 cities")
    rng = random.Random(seed)
    for attempt in range(10_000):
        matrix = [[0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                matrix[i][j] = matrix[j][i] = rng.randint(10, 100)
        instance_id = f"TSPV1-{seed:010d}-{attempt:04d}"
        # Derive independent deterministic surface streams so labels and layout
        # do not become spuriously tied to city count or matrix retry count.
        label_seed = int(
            hashlib.sha256(f"{seed}:{attempt}:labels".encode()).hexdigest()[:12], 16
        )
        surface_seed = int(
            hashlib.sha256(f"{seed}:{attempt}:surface".encode()).hexdigest()[:12], 16
        )
        cities = city_labels(label_seed, n)
        ir = build_canonical_ir(instance_id, cities, matrix)
        components = len(ir["cycle_cover_oracle"]["cycles"])
        gap = float(ir["relative_subtour_gap"])
        cover_condition = components >= 2 if require_disconnected_cover else components == 1
        if cover_condition and min_gap <= gap <= max_gap:
            question = render_question(ir, surface_seed)
            label_family = (
                "numeric" if cities[0] == "1" else "letters_A" if cities[0] == "A" else "letters_E"
            )
            return {
                "schema_version": "tsp_generated_question_v1",
                "id": instance_id,
                "question": question,
                "answer": float(ir["oracle"]["objective"]),
                "canonical_ir": ir,
                "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
                "parameter_sha256": canonical_sha256({"cities": cities, "matrix": matrix}),
                "metadata": {
                    "family": "symmetric_closed_tsp",
                    "difficulty": f"N{n}",
                    "failure_focus": failure_focus,
                    "split": "train_pool",
                    "subtour_exposing": components >= 2,
                    "label_family": label_family,
                    "surface_style": ("row_prose", "row_bullets", "pairwise_undirected")[
                        surface_seed % 3
                    ],
                },
            }
    raise RuntimeError(f"unable to generate a defect-exposing instance for seed {seed}")


def generate_equal_gap_instance(seed: int, n: int) -> dict[str, Any]:
    """Construct a diverse zero-gap stability case with additive edge costs."""
    if n not in {4, 5, 6}:
        raise ValueError("v1 generation supports 4, 5, or 6 cities")
    rng = random.Random(seed)
    weights = [rng.randint(5, 45) for _ in range(n)]
    matrix = [
        [0 if i == j else weights[i] + weights[j] for j in range(n)]
        for i in range(n)
    ]
    label_seed = int(hashlib.sha256(f"{seed}:equal:labels".encode()).hexdigest()[:12], 16)
    surface_seed = int(hashlib.sha256(f"{seed}:equal:surface".encode()).hexdigest()[:12], 16)
    cities = city_labels(label_seed, n)
    instance_id = f"TSPV1-EQUAL-{seed:010d}"
    ir = build_canonical_ir(instance_id, cities, matrix)
    if ir["oracle"]["objective"] != ir["cycle_cover_oracle"]["objective"]:
        raise AssertionError("additive construction must have zero assignment gap")
    question = render_question(ir, surface_seed)
    label_family = (
        "numeric" if cities[0] == "1" else "letters_A" if cities[0] == "A" else "letters_E"
    )
    return {
        "schema_version": "tsp_generated_question_v1",
        "id": instance_id,
        "question": question,
        "answer": float(ir["oracle"]["objective"]),
        "canonical_ir": ir,
        "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
        "parameter_sha256": canonical_sha256({"cities": cities, "matrix": matrix}),
        "metadata": {
            "family": "symmetric_closed_tsp",
            "difficulty": f"N{n}",
            "failure_focus": "F3_relation_stability_zero_gap",
            "split": "train_pool",
            "subtour_exposing": False,
            "label_family": label_family,
            "surface_style": ("row_prose", "row_bullets", "pairwise_undirected")[
                surface_seed % 3
            ],
        },
    }
