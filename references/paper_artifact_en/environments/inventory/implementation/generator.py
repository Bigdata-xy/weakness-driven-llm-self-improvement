#!/usr/bin/env python3
"""Deterministic generation of protected-set-disjoint inventory instances."""

from __future__ import annotations

import random
from typing import Any

try:
    from .canonical import ENVIRONMENT_ID, ENVIRONMENT_VERSION, SCHEMA_VERSION, build_canonical_ir
    from .solver import solve_instance
except ImportError:
    from canonical import ENVIRONMENT_ID, ENVIRONMENT_VERSION, SCHEMA_VERSION, build_canonical_ir
    from solver import solve_instance


DIFFICULTY_SPECS = {
    "D0": {"locations": (4, 4), "deficits": (1, 2), "multi_hop_probability": 0.40},
    "D1": {"locations": (5, 5), "deficits": (2, 3), "multi_hop_probability": 0.33},
    "D2": {"locations": (6, 6), "deficits": (1, 4), "multi_hop_probability": 0.67},
    "D3": {"locations": (7, 7), "deficits": (2, 3), "multi_hop_probability": 0.80},
}

FOCUSES = {
    "F0_minimum_inventory_slack",
    "F1_node_balance_direction",
    "F2_directed_cost_orientation",
    "F3_complete_arc_domain",
    "F4_multi_hop_leg_accounting",
    "F5_index_cost_consistency",
    "F6_integrated_transshipment_compilation",
}

SURFACE_MODES = {"P0_combined_inventory_rows", "P1_separate_inventory_and_need_rows"}


def _inventories(n: int, deficit_count: int, high_slack: bool, rng: random.Random) -> tuple[list[int], list[int]]:
    # Draw current and required quantities from the integer range 1..500.
    # Rejection sampling enforces the specified deficit count and surplus bounds.
    for _ in range(20000):
        current = [rng.randint(1, 500) for _ in range(n)]
        minimum = [rng.randint(1, 500) for _ in range(n)]
        observed_deficits = sum(current[index] < minimum[index] for index in range(n))
        total_slack = sum(current) - sum(minimum)
        deficit_volume = sum(max(0, minimum[index] - current[index]) for index in range(n))
        if observed_deficits != deficit_count:
            continue
        if total_slack <= 0 or not 7 <= total_slack <= 1134:
            continue
        if not 19 <= deficit_volume <= 690:
            continue
        if high_slack and total_slack < 276:
            continue
        return current, minimum
    raise RuntimeError("could not generate inventories inside configured generation bounds")


def _direct_dominant_costs(n: int, rng: random.Random) -> dict[tuple[int, int], int]:
    source_component = [rng.randint(1, 25) for _ in range(n)]
    destination_component = [rng.randint(1, 25) for _ in range(n)]
    return {
        (source, destination): source_component[source] + destination_component[destination]
        for source in range(n)
        for destination in range(n)
        if source != destination
    }


def _multi_hop_costs(
    n: int,
    current: list[int],
    minimum: list[int],
    rng: random.Random,
) -> dict[tuple[int, int], int]:
    costs = {
        (source, destination): rng.randint(1, 50)
        for source in range(n)
        for destination in range(n)
        if source != destination
    }
    surplus = [index for index in range(n) if current[index] > minimum[index]]
    deficit = [index for index in range(n) if current[index] < minimum[index]]
    source = rng.choice(surplus)
    destination = rng.choice(deficit)
    bridge = rng.choice([index for index in range(n) if index not in {source, destination}])
    costs[source, destination] = rng.randint(38, 50)
    costs[source, bridge] = rng.randint(1, 3)
    costs[bridge, destination] = rng.randint(1, 3)
    return costs


def generate_instance(
    seed: int,
    difficulty: str,
    surface_mode: str,
    compiler_focus: str,
    required_multi_hop: bool | None = None,
) -> dict[str, Any]:
    if difficulty not in DIFFICULTY_SPECS:
        raise ValueError(f"unknown difficulty: {difficulty}")
    if surface_mode not in SURFACE_MODES:
        raise ValueError(f"unknown surface mode: {surface_mode}")
    if compiler_focus not in FOCUSES:
        raise ValueError(f"unknown compiler focus: {compiler_focus}")
    spec = DIFFICULTY_SPECS[difficulty]
    routing_rng = random.Random(seed * 65537 + 97)
    require_multi_hop = routing_rng.random() < float(spec["multi_hop_probability"])
    if compiler_focus == "F4_multi_hop_leg_accounting":
        require_multi_hop = True
    if required_multi_hop is not None:
        require_multi_hop = bool(required_multi_hop)
    if compiler_focus == "F4_multi_hop_leg_accounting" and not require_multi_hop:
        raise ValueError("F4 requires a multi-hop instance")
    for candidate_index in range(256):
        rng = random.Random(seed * 1009 + candidate_index * 9176 + 31)
        n = rng.randint(*spec["locations"])
        deficit_count = rng.randint(*spec["deficits"])
        current, minimum = _inventories(
            n, deficit_count, compiler_focus == "F0_minimum_inventory_slack", rng
        )
        costs = (
            _multi_hop_costs(n, current, minimum, rng)
            if require_multi_hop
            else _direct_dominant_costs(n, rng)
        )
        instance = {
            "schema_version": SCHEMA_VERSION,
            "environment_id": ENVIRONMENT_ID,
            "environment_version": ENVIRONMENT_VERSION,
            "instance_id": f"INVENTORY-{seed:08d}-{candidate_index:03d}",
            "seed": seed,
            "difficulty": difficulty,
            "surface_mode": surface_mode,
            "compiler_focus": compiler_focus,
            "locations": [
                {
                    "location_id": index,
                    "current_inventory": current[index],
                    "minimum_inventory": minimum[index],
                }
                for index in range(n)
            ],
            "directed_costs": [
                {"source": source, "destination": destination, "unit_cost": cost}
                for (source, destination), cost in sorted(costs.items())
            ],
            "route_capacity_policy": "unbounded",
            "minimum_inventory_policy": "lower_bound_surplus_may_remain",
            "metadata": {"candidate_index": candidate_index},
        }
        ir = build_canonical_ir(instance)
        instance["metadata"].update(
            {
                "parameter_sha256": ir["parameter_sha256"],
                "total_slack": ir["total_slack"],
                "location_count": n,
            }
        )
        oracle = solve_instance(instance)
        if bool(oracle["multi_hop_required"]) == bool(require_multi_hop):
            instance["metadata"]["multi_hop_required"] = oracle["multi_hop_required"]
            instance["metadata"]["routing_class_source"] = (
                "explicit_schedule" if required_multi_hop is not None else "difficulty_probability"
            )
            return instance
    raise RuntimeError("could not generate an instance in the requested multi-hop class")
