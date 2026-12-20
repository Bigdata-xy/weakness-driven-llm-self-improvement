#!/usr/bin/env python3
"""Deterministic Job-shop generator for constraint-complete compilation training."""

from __future__ import annotations

import random
from itertools import combinations
from typing import Any

try:
    from .common import canonical_sha256, load_config, operation_key
except ImportError:
    from common import canonical_sha256, load_config, operation_key


ENVIRONMENT_ID = "job_shop_precedence_machine_disjunction_sft"
ENVIRONMENT_VERSION = "1.8.0"
INSTANCE_SCHEMA_VERSION = "job_shop_instance_v2"
DIFFICULTIES = tuple(f"D{i}" for i in range(6))
CONFLICT_MODES = (
    "P0_machine_groups",
    "P1_explicit_pairs",
    "P2_hybrid_consistent",
    "P3_prose_pairs",
    "P4_narrative_pairs",
    "P5_machine_groups",
)
COMPILER_FOCUSES = (
    "F0_precedence_only_negative_control",
    "F1_precedence_chain_completion",
    "F2_machine_group_pair_expansion",
    "F3_directional_disjunction_lags",
    "F4_operation_key_consistency",
    "F5_makespan_completion",
    "F6_integrated_compilation",
)
MACHINE_GROUP_MODES = {"P0_machine_groups", "P5_machine_groups"}
MACHINE_VISIBLE_MODES = MACHINE_GROUP_MODES | {"P2_hybrid_consistent"}
FIXED_BIG_M_MODES = {
    "P3_prose_pairs",
    "P4_narrative_pairs",
    "P5_machine_groups",
}


def difficulty_catalog() -> dict[str, Any]:
    return load_config("difficulty_presets.json")


def difficulty_descriptor(difficulty: str) -> dict[str, Any]:
    catalog = difficulty_catalog()
    if difficulty not in catalog["levels"]:
        raise ValueError(f"unknown difficulty: {difficulty}")
    return dict(catalog["levels"][difficulty])


def conflict_mode_catalog() -> dict[str, Any]:
    return load_config("conflict_payload_modes.json")


def conflict_mode_descriptor(conflict_mode: str) -> dict[str, Any]:
    catalog = conflict_mode_catalog()
    if conflict_mode not in catalog["modes"]:
        raise ValueError(f"unknown conflict mode: {conflict_mode}")
    return dict(catalog["modes"][conflict_mode])


def compiler_focus_catalog() -> dict[str, Any]:
    return load_config("compiler_focus_presets.json")


def compiler_focus_descriptor(compiler_focus: str) -> dict[str, Any]:
    catalog = compiler_focus_catalog()
    if compiler_focus not in catalog["focuses"]:
        raise ValueError(f"unknown compiler focus: {compiler_focus}")
    return dict(catalog["focuses"][compiler_focus])


def _weighted_background_ids() -> list[str]:
    profiles = load_config("background_profiles.json")["profiles"]
    weighted: list[str] = []
    for profile_id, profile in profiles.items():
        weighted.extend([profile_id] * int(profile["weight"]))
    return weighted


def _choose_machine(
    rng: random.Random,
    machine_count: int,
    hot_machine_share: float,
    previous_machine: int | None,
    repeat_probability: float,
) -> int:
    if previous_machine is not None and rng.random() < repeat_probability:
        return previous_machine
    candidate = 0 if rng.random() < hot_machine_share else rng.randrange(machine_count)
    if previous_machine is not None and candidate == previous_machine and machine_count > 1:
        candidate = (candidate + 1 + rng.randrange(machine_count - 1)) % machine_count
    return candidate


def _ensure_machine_coverage(jobs: list[dict[str, Any]], machine_count: int) -> None:
    operations = [operation for job in jobs for operation in job["operations"]]
    used = {operation["machine_id"] for operation in operations}
    missing = [machine for machine in range(machine_count) if machine not in used]
    for index, machine in enumerate(missing):
        operations[-(index + 1)]["machine_id"] = machine


def _ensure_shared_machine(jobs: list[dict[str, Any]]) -> None:
    counts: dict[int, int] = {}
    for job in jobs:
        for operation in job["operations"]:
            machine = int(operation["machine_id"])
            counts[machine] = counts.get(machine, 0) + 1
    if counts and max(counts.values()) >= 2:
        return
    jobs[-1]["operations"][-1]["machine_id"] = jobs[0]["operations"][0]["machine_id"]


def _processing_map(jobs: list[dict[str, Any]]) -> dict[str, int]:
    return {
        operation_key(int(job["job_id"]), int(operation["operation_id"])): int(
            operation["processing_time"]
        )
        for job in jobs
        for operation in job["operations"]
    }


def _machine_pairs(jobs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    groups: dict[int, list[str]] = {}
    for job in jobs:
        for operation in job["operations"]:
            key = operation_key(int(job["job_id"]), int(operation["operation_id"]))
            groups.setdefault(int(operation["machine_id"]), []).append(key)
    pairs: list[tuple[str, str]] = []
    for machine in sorted(groups):
        pairs.extend(combinations(sorted(groups[machine]), 2))
    return sorted(set(pairs))


def _explicit_graph_pairs(
    jobs: list[dict[str, Any]], target_count: int, rng: random.Random
) -> list[tuple[str, str]]:
    """Generate a sparse non-clique graph with cross/within-job edges."""
    if target_count <= 0:
        return []
    keys = sorted(_processing_map(jobs))
    all_pairs = list(combinations(keys, 2))
    rng.shuffle(all_pairs)

    def job_id(key: str) -> int:
        return int(key.split("_", 1)[0][1:])

    cross = [pair for pair in all_pairs if job_id(pair[0]) != job_id(pair[1])]
    within = [pair for pair in all_pairs if job_id(pair[0]) == job_id(pair[1])]
    desired_within = min(len(within), max(1, target_count // 5))
    selected = within[:desired_within] + cross[: max(0, target_count - desired_within)]
    if len(selected) < target_count:
        used = set(selected)
        selected.extend(pair for pair in all_pairs if pair not in used)
    return sorted(selected[: max(1, min(target_count, len(all_pairs)))])


def _all_operation_rows(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [operation for job in jobs for operation in job["operations"]]


def _assign_dedicated_machines(jobs: list[dict[str, Any]]) -> int:
    operations = _all_operation_rows(jobs)
    for machine_id, operation in enumerate(operations):
        operation["machine_id"] = machine_id
    return len(operations)


def _base_apply_compiler_focus(
    jobs: list[dict[str, Any]],
    compiler_focus: str,
    difficulty_rank: int,
    duration_high: int,
    rng: random.Random,
) -> int:
    """Create a topology that isolates one observed compiler failure family."""
    operations = _all_operation_rows(jobs)
    machine_count = _assign_dedicated_machines(jobs)
    if compiler_focus in {
        "F0_precedence_only_negative_control",
        "F5_makespan_completion",
    }:
        return machine_count

    shuffled = list(operations)
    rng.shuffle(shuffled)
    groups: list[list[dict[str, Any]]] = []
    if compiler_focus == "F1_precedence_chain_completion":
        # Keep one small conflict pair so the primary burden remains the full job chain.
        groups = [shuffled[:2]]
    elif compiler_focus == "F2_machine_group_pair_expansion":
        # The wide/unit-duration stratum uses a group of size four.
        target_size = 4 if difficulty_rank == 4 else max(3, min(9, 3 + difficulty_rank))
        group_size = min(len(shuffled), target_size)
        groups = [shuffled[:group_size]]
    elif compiler_focus == "F3_directional_disjunction_lags":
        pair_count = min(max(1, difficulty_rank), len(shuffled) // 2)
        for pair_index in range(pair_count):
            first = shuffled[2 * pair_index]
            second = shuffled[2 * pair_index + 1]
            if first["processing_time"] == second["processing_time"]:
                second["processing_time"] = (
                    second["processing_time"] + 1
                    if second["processing_time"] < duration_high
                    else max(1, second["processing_time"] - 1)
                )
            groups.append([first, second])
    elif compiler_focus == "F4_operation_key_consistency":
        # One within-job pair plus one cross-job pair forces globally unique identities.
        within = jobs[0]["operations"][:2]
        used = {id(operation) for operation in within}
        cross: list[dict[str, Any]] = []
        for job in jobs[1:]:
            for operation in job["operations"]:
                if id(operation) not in used:
                    cross.append(operation)
                    break
            if cross:
                break
        for operation in jobs[-1]["operations"]:
            if id(operation) not in used and operation not in cross:
                cross.append(operation)
                break
        groups = [within, cross[:2]]
    elif compiler_focus == "F6_integrated_compilation":
        # Restore a mixed topology with several groups and dedicated operations.
        group_count = min(max(2, difficulty_rank), max(2, len(shuffled) // 3))
        cursor = 0
        for group_id in range(group_count):
            group_size = 2 + ((difficulty_rank + group_id) % 2)
            group = shuffled[cursor : cursor + group_size]
            if len(group) >= 2:
                groups.append(group)
            cursor += group_size
            if cursor >= len(shuffled):
                break
    else:
        raise ValueError(f"unknown compiler focus: {compiler_focus}")

    grouped_ids: set[int] = set()
    for machine_id, group in enumerate(groups):
        for operation in group:
            operation["machine_id"] = machine_id
            grouped_ids.add(id(operation))
    next_machine = len(groups)
    for operation in operations:
        if id(operation) not in grouped_ids:
            operation["machine_id"] = next_machine
            next_machine += 1
    return next_machine


def _pair_records(
    pairs: list[tuple[str, str]], processing: dict[str, int]
) -> list[dict[str, Any]]:
    return [
        {
            "first": first,
            "second": second,
            "lag_first_before_second": processing[first],
            "lag_second_before_first": processing[second],
        }
        for first, second in pairs
    ]


def _resource_load_proxy(
    jobs: list[dict[str, Any]], pairs: list[tuple[str, str]], conflict_mode: str
) -> int:
    if conflict_mode in MACHINE_VISIBLE_MODES:
        loads: dict[int, int] = {}
        for job in jobs:
            for operation in job["operations"]:
                machine = int(operation["machine_id"])
                loads[machine] = loads.get(machine, 0) + 1
        return max(loads.values())
    degree: dict[str, int] = {key: 0 for key in _processing_map(jobs)}
    for first, second in pairs:
        degree[first] += 1
        degree[second] += 1
    return max(degree.values()) + 1


def _complexity_components(
    jobs: list[dict[str, Any]], pairs: list[tuple[str, str]], conflict_mode: str
) -> dict[str, float]:
    operation_count = sum(len(job["operations"]) for job in jobs)
    longest_chain = max(len(job["operations"]) for job in jobs)
    load_proxy = _resource_load_proxy(jobs, pairs, conflict_mode)
    score = operation_count + 0.6 * len(pairs) + 2.0 * longest_chain + 1.5 * load_proxy
    return {
        "operations": operation_count,
        "conflict_pairs": len(pairs),
        "longest_job_chain": longest_chain,
        "resource_load_proxy": load_proxy,
        "complexity_score": round(score, 6),
    }


def _generate_candidate(
    seed: int,
    difficulty: str,
    descriptor: dict[str, Any],
    conflict_mode: str,
    compiler_focus: str,
    retry: int,
) -> tuple[list[dict[str, Any]], int, str, list[tuple[str, str]], dict[str, float]]:
    mode_rank = CONFLICT_MODES.index(conflict_mode)
    focus_rank = COMPILER_FOCUSES.index(compiler_focus)
    rng = random.Random(
        (seed + 1) * 1009
        + descriptor["rank"] * 9176
        + mode_rank * 15485863
        + focus_rank * 32452843
        + retry * 1000003
    )
    shape_mode = "standard"
    active_descriptor = descriptor
    if "shape_modes" in descriptor:
        shape_ids = tuple(descriptor["shape_modes"])
        shape_mode = shape_ids[(seed + mode_rank) % len(shape_ids)]
        active_descriptor = {**descriptor, **descriptor["shape_modes"][shape_mode]}
    job_count = rng.randint(*active_descriptor["job_count"])
    machine_count = rng.randint(*active_descriptor["machine_count"])
    # A shape may narrow the duration regime.  This is used by the wide
    # profile, whose unit-duration jobs form a distinct structural mode rather than
    # an accidental edge case of the generic D4 sampler.
    duration_low, duration_high = active_descriptor.get(
        "duration_range", descriptor["duration_range"]
    )
    jobs: list[dict[str, Any]] = []
    for job_id in range(job_count):
        operation_count = rng.randint(*active_descriptor["operations_per_job"])
        operations: list[dict[str, int]] = []
        previous_machine: int | None = None
        for operation_id in range(operation_count):
            machine_id = _choose_machine(
                rng,
                machine_count,
                float(descriptor["hot_machine_share"]),
                previous_machine,
                float(descriptor["repeat_machine_probability"]),
            )
            operations.append(
                {
                    "operation_id": operation_id,
                    "machine_id": machine_id,
                    "processing_time": rng.randint(duration_low, duration_high),
                }
            )
            previous_machine = machine_id
        jobs.append({"job_id": job_id, "operations": operations})
    machine_count = _apply_compiler_focus(
        jobs,
        compiler_focus,
        int(descriptor["rank"]),
        int(duration_high),
        rng,
    )
    derived_pairs = _machine_pairs(jobs)
    pairs = (
        derived_pairs
        if conflict_mode in MACHINE_VISIBLE_MODES
        else _explicit_graph_pairs(jobs, len(derived_pairs), rng)
    )
    metrics = _complexity_components(jobs, pairs, conflict_mode)
    return jobs, machine_count, shape_mode, pairs, metrics


def _parameter_payload(
    difficulty: str,
    jobs: list[dict[str, Any]],
    machine_count: int,
    conflict_mode: str,
    explicit_conflict_pairs: list[dict[str, Any]],
    big_m: int,
    compiler_focus: str,
) -> dict[str, Any]:
    return {
        "difficulty": difficulty,
        "jobs": jobs,
        "machine_count": machine_count,
        "conflict_mode": conflict_mode,
        "explicit_conflict_pairs": explicit_conflict_pairs,
        "big_m": big_m,
        "compiler_focus": compiler_focus,
    }


def generate_instance(
    seed: int,
    difficulty: str = "D0",
    conflict_mode: str = "P0_machine_groups",
    compiler_focus: str = "F6_integrated_compilation",
) -> dict[str, Any]:
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    descriptor = difficulty_descriptor(difficulty)
    conflict_mode_descriptor(conflict_mode)
    focus_descriptor = compiler_focus_descriptor(compiler_focus)
    if difficulty not in set(focus_descriptor["allowed_difficulties"]):
        raise ValueError(f"{compiler_focus} is not allowed at {difficulty}")
    lower, upper = [float(value) for value in descriptor["complexity_score_range"]]
    selected: tuple[
        list[dict[str, Any]], int, str, list[tuple[str, str]], dict[str, float], int
    ] | None = None
    for retry in range(10000):
        jobs, machine_count, shape_mode, pairs, metrics = _generate_candidate(
            seed, difficulty, descriptor, conflict_mode, compiler_focus, retry
        )
        if lower <= float(metrics["complexity_score"]) < upper:
            selected = jobs, machine_count, shape_mode, pairs, metrics, retry
            break
    if selected is None:
        raise RuntimeError(f"could not generate an in-band {difficulty}/{conflict_mode} instance")
    jobs, machine_count, shape_mode, pairs, metrics, retry = selected
    processing = _processing_map(jobs)
    explicit_records = (
        [] if conflict_mode in MACHINE_GROUP_MODES else _pair_records(pairs, processing)
    )
    if conflict_mode not in MACHINE_VISIBLE_MODES:
        public_jobs = [
            {
                "job_id": int(job["job_id"]),
                "operations": [
                    {
                        "operation_id": int(operation["operation_id"]),
                        "processing_time": int(operation["processing_time"]),
                    }
                    for operation in job["operations"]
                ],
            }
            for job in jobs
        ]
        public_machine_count = 0
    else:
        public_jobs = jobs
        public_machine_count = machine_count
    horizon = sum(processing.values())
    big_m = 100000 if conflict_mode in FIXED_BIG_M_MODES else horizon
    payload = _parameter_payload(
        difficulty,
        public_jobs,
        public_machine_count,
        conflict_mode,
        explicit_records,
        big_m,
        compiler_focus,
    )
    parameter_sha256 = canonical_sha256(payload)
    backgrounds = _weighted_background_ids()
    mode_rank = CONFLICT_MODES.index(conflict_mode)
    background_profile_id = backgrounds[
        (seed + descriptor["rank"] * 3 + mode_rank * 7) % len(backgrounds)
    ]
    focus_rank = COMPILER_FOCUSES.index(compiler_focus)
    instance_id = f"JOBSHOP_{difficulty}_F{focus_rank}_P{mode_rank}_{seed}_{parameter_sha256[:12]}"
    return {
        "schema_version": INSTANCE_SCHEMA_VERSION,
        "environment_id": ENVIRONMENT_ID,
        "environment_version": ENVIRONMENT_VERSION,
        "instance_id": instance_id,
        "difficulty": difficulty,
        "conflict_mode": conflict_mode,
        "compiler_focus": compiler_focus,
        "jobs": public_jobs,
        "machine_count": public_machine_count,
        "explicit_conflict_pairs": explicit_records,
        "big_m": big_m,
        "background_profile_id": background_profile_id,
        "metadata": {
            "seed": seed,
            "difficulty_rank": int(descriptor["rank"]),
            "conflict_mode_rank": mode_rank,
            "compiler_focus_rank": focus_rank,
            "shape_mode": shape_mode,
            "generator": "independent_job_shop_sft_generator_v1_8",
            "parameter_sha256": parameter_sha256,
            "generation_retry": retry,
            "complexity_score": metrics["complexity_score"],
            "complexity_components": metrics,
            "difficulty_role": descriptor["role"],
            "compiler_focus_role": focus_descriptor["target_defect"],
            "training_eligible_default": True,
        },
    }


def _apply_compiler_focus(jobs,focus,rank,duration_high,rng):
    from .topology import diversified_focus
    return diversified_focus(_base_apply_compiler_focus,jobs,focus,rank,duration_high,rng)
