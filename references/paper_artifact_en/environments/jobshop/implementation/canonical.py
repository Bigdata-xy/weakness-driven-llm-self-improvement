#!/usr/bin/env python3
"""Canonical IR for precedence chains, machine groups, and explicit conflicts."""

from __future__ import annotations

from itertools import combinations
from typing import Any

try:
    from .common import canonical_sha256, operation_key
except ImportError:
    from common import canonical_sha256, operation_key


def _parameter_payload(instance: dict[str, Any]) -> dict[str, Any]:
    return {
        "difficulty": instance["difficulty"],
        "jobs": instance["jobs"],
        "machine_count": instance["machine_count"],
        "conflict_mode": instance["conflict_mode"],
        "explicit_conflict_pairs": instance["explicit_conflict_pairs"],
        "big_m": instance["big_m"],
        "compiler_focus": instance["compiler_focus"],
    }


def build_canonical_ir(instance: dict[str, Any]) -> dict[str, Any]:
    mode = str(instance["conflict_mode"])
    machine_count = int(instance["machine_count"])
    operations: list[dict[str, Any]] = []
    precedence_arcs: list[dict[str, Any]] = []
    machine_groups: dict[str, list[str]] = {
        f"M{machine}": [] for machine in range(machine_count)
    }
    processing: dict[str, int] = {}
    horizon = 0
    for job in instance["jobs"]:
        job_id = int(job["job_id"])
        for operation in job["operations"]:
            operation_id = int(operation["operation_id"])
            key = operation_key(job_id, operation_id)
            processing_time = int(operation["processing_time"])
            machine_id = operation.get("machine_id")
            row = {
                "key": key,
                "job_id": job_id,
                "operation_id": operation_id,
                "processing_time": processing_time,
                "machine_id": int(machine_id) if machine_id is not None else None,
            }
            operations.append(row)
            processing[key] = processing_time
            if machine_id is not None:
                machine_groups[f"M{int(machine_id)}"].append(key)
            horizon += processing_time
        for operation_id in range(len(job["operations"]) - 1):
            before = operation_key(job_id, operation_id)
            after = operation_key(job_id, operation_id + 1)
            precedence_arcs.append(
                {"before": before, "after": after, "lag": processing[before]}
            )

    if mode in {"P0_machine_groups", "P5_machine_groups"}:
        conflicts: list[dict[str, Any]] = []
        for machine_key in sorted(machine_groups, key=lambda value: int(value[1:])):
            for first, second in combinations(sorted(machine_groups[machine_key]), 2):
                conflicts.append(
                    {
                        "first": first,
                        "second": second,
                        "lag_first_before_second": processing[first],
                        "lag_second_before_first": processing[second],
                        "source": "derived_machine_group",
                        "machine": machine_key,
                    }
                )
    else:
        conflicts = [
            {
                "first": str(pair["first"]),
                "second": str(pair["second"]),
                "lag_first_before_second": int(pair["lag_first_before_second"]),
                "lag_second_before_first": int(pair["lag_second_before_first"]),
                "source": "explicit_pair",
                "machine": None,
            }
            for pair in instance["explicit_conflict_pairs"]
        ]
        if mode == "P2_hybrid_consistent":
            pair_to_machine: dict[tuple[str, str], str] = {}
            for machine_key in sorted(machine_groups, key=lambda value: int(value[1:])):
                for first, second in combinations(sorted(machine_groups[machine_key]), 2):
                    pair_to_machine[first, second] = machine_key
            for pair in conflicts:
                pair["source"] = "explicit_pair_verified_from_machine_group"
                pair["machine"] = pair_to_machine.get((pair["first"], pair["second"]))

    operations.sort(key=lambda row: (row["job_id"], row["operation_id"]))
    conflicts.sort(key=lambda row: (row["first"], row["second"]))
    parameter_sha256 = canonical_sha256(_parameter_payload(instance))
    return {
        "schema_version": "job_shop_canonical_ir_v2",
        "environment_id": instance["environment_id"],
        "environment_version": instance["environment_version"],
        "instance_id": instance["instance_id"],
        "difficulty": instance["difficulty"],
        "conflict_mode": mode,
        "compiler_focus": instance["compiler_focus"],
        "operations": operations,
        "precedence_arcs": precedence_arcs,
        "machine_groups": machine_groups,
        "conflict_pairs": conflicts,
        "horizon": horizon,
        "big_m": int(instance["big_m"]),
        "counts": {
            "jobs": len(instance["jobs"]),
            "operations": len(operations),
            "machines": len(machine_groups),
            "precedence_arcs": len(precedence_arcs),
            "conflict_pairs": len(conflicts),
            "expected_variables": len(operations) + len(conflicts) + 1,
            "expected_constraints": (
                len(precedence_arcs) + 2 * len(conflicts) + len(operations)
            ),
        },
        "parameter_sha256": parameter_sha256,
    }
