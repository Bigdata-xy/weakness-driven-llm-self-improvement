#!/usr/bin/env python3
"""Canonical IR for directed inventory rebalancing with minimum final stocks."""

from __future__ import annotations

from typing import Any

try:
    from .common import object_sha256
except ImportError:
    from common import object_sha256


ENVIRONMENT_ID = "inventory_transshipment_relation_distillation"
ENVIRONMENT_VERSION = "1.0.0"
SCHEMA_VERSION = "inventory_transshipment_instance_v1"


def arc_key(source: int, destination: int) -> str:
    return f"L{source}->L{destination}"


def build_canonical_ir(instance: dict[str, Any]) -> dict[str, Any]:
    locations = sorted(instance["locations"], key=lambda row: int(row["location_id"]))
    location_ids = [int(row["location_id"]) for row in locations]
    current = {int(row["location_id"]): int(row["current_inventory"]) for row in locations}
    minimum = {int(row["location_id"]): int(row["minimum_inventory"]) for row in locations}
    arcs = sorted(
        (
            {
                "source": int(row["source"]),
                "destination": int(row["destination"]),
                "unit_cost": int(row["unit_cost"]),
                "key": arc_key(int(row["source"]), int(row["destination"])),
            }
            for row in instance["directed_costs"]
        ),
        key=lambda row: (row["source"], row["destination"]),
    )
    net_surplus = {index: current[index] - minimum[index] for index in location_ids}
    deficit = {index: -value for index, value in net_surplus.items() if value < 0}
    surplus = {index: value for index, value in net_surplus.items() if value > 0}
    parameters = {
        "location_ids": location_ids,
        "current_inventory": current,
        "minimum_inventory": minimum,
        "directed_costs": [
            [row["source"], row["destination"], row["unit_cost"]] for row in arcs
        ],
    }
    n = len(location_ids)
    return {
        "instance_id": instance["instance_id"],
        "locations": locations,
        "location_ids": location_ids,
        "current_inventory": current,
        "minimum_inventory": minimum,
        "net_surplus": net_surplus,
        "deficit": deficit,
        "surplus": surplus,
        "directed_arcs": arcs,
        "arc_cost": {
            (row["source"], row["destination"]): row["unit_cost"] for row in arcs
        },
        "counts": {
            "locations": n,
            "directed_arcs": len(arcs),
            "deficit_locations": len(deficit),
            "surplus_locations": len(surplus),
            "expected_flow_variables": n * (n - 1),
            "expected_balance_constraints": n,
        },
        "total_current": sum(current.values()),
        "total_minimum": sum(minimum.values()),
        "total_slack": sum(current.values()) - sum(minimum.values()),
        "total_deficit": sum(deficit.values()),
        "parameter_sha256": object_sha256(parameters),
    }
