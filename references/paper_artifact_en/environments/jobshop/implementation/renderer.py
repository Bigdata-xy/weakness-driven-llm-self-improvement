#!/usr/bin/env python3
"""Natural-language surface renderer for Job-shop scheduling."""

from __future__ import annotations

import hashlib
from typing import Any

try:
    from .canonical import build_canonical_ir
    from .common import load_config, text_sha256
except ImportError:
    from canonical import build_canonical_ir
    from common import load_config, text_sha256


EXPOSURE_LEVELS = ("EB",)

_PLANNING_PURPOSES = (
    "release sequencing",
    "capacity balancing",
    "dispatch coordination",
    "delivery-risk review",
    "bottleneck assessment",
    "workload planning",
    "resource commitment",
    "order-flow analysis",
    "service readiness",
    "route coordination",
    "completion forecasting",
    "queue reduction",
)
_PLANNING_AUDIENCES = (
    "operations desk",
    "scheduling team",
    "resource manager",
    "delivery group",
    "planning office",
    "workshop coordinator",
    "dispatch team",
    "process analyst",
    "production controller",
    "service planner",
    "capacity lead",
    "shift coordinator",
)
_PLANNING_CADENCES = (
    "daily operating review",
    "rolling plan update",
    "shift handover",
    "near-term planning cycle",
    "weekly coordination meeting",
    "resource review",
    "execution readiness check",
    "delivery planning session",
)
_PLANNING_FOCUSES = (
    "stable handoffs",
    "timely completion",
    "resource continuity",
    "predictable flow",
    "balanced queues",
    "reliable commitments",
    "smooth execution",
    "clear priorities",
    "operational resilience",
    "coordinated releases",
    "capacity awareness",
    "delivery confidence",
)


def _diversified_script_context(instance: dict[str, Any], exposure_level: str, context: str) -> str:
    """Add stable non-mathematical variety to script anchors and fallbacks."""
    key = f"{instance['instance_id']}|{exposure_level}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    purpose = _PLANNING_PURPOSES[digest[0] % len(_PLANNING_PURPOSES)]
    audience = _PLANNING_AUDIENCES[digest[1] % len(_PLANNING_AUDIENCES)]
    cadence = _PLANNING_CADENCES[digest[2] % len(_PLANNING_CADENCES)]
    focus = _PLANNING_FOCUSES[digest[3] % len(_PLANNING_FOCUSES)]
    return (
        f"{context} The {audience} uses this timetable for {purpose}. "
        f"It is revisited during the {cadence}, with attention to {focus}."
    )


def exposure_catalog() -> dict[str, Any]:
    return load_config("exposure_presets.json")


def exposure_descriptor(exposure_level: str) -> dict[str, Any]:
    catalog = exposure_catalog()
    if exposure_level not in catalog["levels"]:
        raise ValueError(f"unknown exposure level: {exposure_level}")
    return dict(catalog["levels"][exposure_level])


def _background(instance: dict[str, Any]) -> dict[str, Any]:
    profiles = load_config("background_profiles.json")["profiles"]
    profile_id = instance["background_profile_id"]
    if profile_id not in profiles:
        raise ValueError(f"unknown background profile: {profile_id}")
    return dict(profiles[profile_id])


def identity_catalog() -> dict[str, Any]:
    return load_config("surface_identity_presets.json")


def _identity_profile(
    instance: dict[str, Any],
    exposure_level: str,
    representation_profile_id: str,
    requested: str | None = None,
) -> str:
    catalog = identity_catalog()
    if requested is not None:
        if requested not in catalog["profiles"]:
            raise ValueError(f"unknown operation identity profile: {requested}")
        return requested
    profile_ids = tuple(catalog["exposure_profile_mix"][exposure_level])
    selector = hashlib.sha256(
        (
            f"{instance['instance_id']}|{exposure_level}|" f"{representation_profile_id}|identity"
        ).encode("utf-8")
    ).digest()
    return profile_ids[int.from_bytes(selector[:4], "big") % len(profile_ids)]


def _identity_bundle(
    instance: dict[str, Any],
    exposure_level: str,
    representation_profile_id: str,
    requested_profile_id: str | None = None,
) -> dict[str, Any]:
    """Build a bijective surface-label map without changing canonical parameters."""
    profile_id = _identity_profile(
        instance, exposure_level, representation_profile_id, requested_profile_id
    )
    descriptor = identity_catalog()["profiles"][profile_id]
    rows = [
        {
            "canonical_key": f"J{int(job['job_id'])}_O{int(operation['operation_id'])}",
            "job_id": int(job["job_id"]),
            "operation_id": int(operation["operation_id"]),
            "processing_time": int(operation["processing_time"]),
            "machine_id": (
                int(operation["machine_id"]) if operation.get("machine_id") is not None else None
            ),
        }
        for job in instance["jobs"]
        for operation in job["operations"]
    ]
    canonical_rows = sorted(rows, key=lambda row: (row["job_id"], row["operation_id"]))
    aliases: dict[str, dict[str, Any]] = {}
    for global_index, row in enumerate(canonical_rows):
        job_id = int(row["job_id"])
        operation_id = int(row["operation_id"])
        canonical_key = str(row["canonical_key"])
        surface_key = canonical_key
        natural_label = f"Operation {operation_id} of Job {job_id}"
        job_label = f"Job {job_id}"
        pair = [job_id, operation_id]
        global_id = None
        index_contract = "Job and operation labels are zero-based canonical identifiers."
        aliases[canonical_key] = {
            **row,
            "surface_key": surface_key,
            "natural_label": natural_label,
            "job_label": job_label,
            "numeric_pair": pair,
            "global_id": global_id,
        }
    row_order = str(descriptor["row_order"])
    ordered = list(canonical_rows)
    return {
        "schema_version": "job_shop_surface_identity_bundle_v1_6",
        "profile_id": profile_id,
        "profile_name": descriptor["name"],
        "key_style": descriptor["key_style"],
        "row_order": row_order,
        "index_contract": index_contract,
        "aliases": aliases,
        "row_order_canonical_keys": [str(row["canonical_key"]) for row in ordered],
    }


def _surface_operation(key: str, identity: dict[str, Any], *, natural: bool = False) -> str:
    row = identity["aliases"][key]
    return str(row["natural_label"] if natural else row["surface_key"])


def _representation_profile(instance: dict[str, Any], exposure_level: str) -> str:
    """Choose a stable representation without adding another curriculum axis."""
    catalog = load_config("data_representation_presets.json")
    mode = instance["conflict_mode"]
    if mode == "P4_narrative_pairs":
        mix_key = "scheduling_narrative_pair_profile_mix"
    elif mode == "P5_machine_groups":
        mix_key = "scheduling_machine_profile_mix"
    elif mode in {"P1_explicit_pairs", "P3_prose_pairs"}:
        mix_key = "explicit_pair_profile_mix"
    else:
        mix_key = "exposure_profile_mix"
    profile_ids = tuple(catalog[mix_key][exposure_level])
    seed = int(instance["metadata"]["seed"])
    rank = int(instance["metadata"]["difficulty_rank"])
    return profile_ids[(seed + 5 * rank) % len(profile_ids)]


def _operation_data(
    instance: dict[str, Any], labels: dict[str, Any], profile_id: str, identity: dict[str, Any]
) -> str:
    """Serialize one canonical payload through structurally different surfaces."""
    jobs = instance["jobs"]
    resource = str(labels["resource"])
    if profile_id == "R12_longform_pairs":
        paragraphs = []
        for job in jobs:
            duration_text = ", ".join(
                (
                    f"Operation {operation['operation_id']} takes {operation['processing_time']} units"
                    for operation in job["operations"]
                )
            )
            precedence_text = ", ".join(
                (
                    f"Operation {right['operation_id']} starts at least {left['processing_time']} units after Operation {left['operation_id']} starts"
                    for left, right in zip(job["operations"], job["operations"][1:])
                )
            )
            paragraphs.append(
                f"Job {job['job_id']} has {len(job['operations'])} operations: {duration_text}. Its required sequence means {precedence_text}."
            )
        return "\n\n".join(paragraphs)
    if profile_id == "R13_natural_jobs":
        paragraphs = [
            f"There are {len(jobs)} jobs. Each job contains a required sequence of operations."
        ]
        ordinals = ("first", "second", "third", "fourth", "fifth", "sixth")
        for job in jobs:
            descriptions = []
            for operation in job["operations"]:
                operation_id = int(operation["operation_id"])
                ordinal = (
                    ordinals[operation_id]
                    if operation_id < len(ordinals)
                    else f"operation {operation_id}"
                )
                text = f"the {ordinal} operation takes {operation['processing_time']} time units"
                if "machine_id" in operation:
                    text += f" and uses {resource} {operation['machine_id']}"
                descriptions.append(text)
            paragraphs.append(
                f"Job {job['job_id']} has {len(descriptions)} operations: "
                + "; ".join(descriptions)
                + "."
            )
        return "\n".join(paragraphs)
    if profile_id == "R14_machine_assignments":
        duration_lines = []
        groups: dict[int, list[str]] = {}
        for job in jobs:
            durations = [str(operation["processing_time"]) for operation in job["operations"]]
            duration_lines.append(
                f"Job {job['job_id']} has {len(durations)} ordered operations with processing times "
                + ", ".join(durations)
                + "."
            )
            for operation in job["operations"]:
                groups.setdefault(int(operation["machine_id"]), []).append(
                    f"Operation {operation['operation_id']} of Job {job['job_id']}"
                )
        machine_lines = [
            f"{resource.capitalize()} {machine} processes " + ", ".join(operations) + "."
            for machine, operations in sorted(groups.items())
        ]
        return "\n".join(duration_lines + machine_lines)
    raise ValueError(f"unknown data representation profile: {profile_id}")


def _explicit_conflict_text(
    ir: dict[str, Any], identity: dict[str, Any], include_lags: bool = False
) -> str:
    entries: list[str] = []
    for pair in ir["conflict_pairs"]:
        first = _surface_operation(pair["first"], identity)
        second = _surface_operation(pair["second"], identity)
        if include_lags:
            entries.append(
                f"({first}, {second}): if {first} is first, the forward lag is "
                f"{pair['lag_first_before_second']}; if {second} is first, the reverse lag is "
                f"{pair['lag_second_before_first']}"
            )
        else:
            entries.append(f"{first} and {second}")
    return "; ".join(entries)


def _natural_operation(key: str, identity: dict[str, Any]) -> str:
    job_token, operation_token = key.split("_")
    return f"Operation {int(operation_token[1:])} of Job {int(job_token[1:])}"


def _conflict_narrative(
    ir: dict[str, Any], identity: dict[str, Any], include_lags: bool = False
) -> str:
    entries: list[str] = []
    for pair in ir["conflict_pairs"]:
        first = _natural_operation(pair["first"], identity)
        second = _natural_operation(pair["second"], identity)
        if include_lags:
            entries.append(
                f"{first} and {second} share one machine. If {first} is processed first, "
                f"{second} starts at least {pair['lag_first_before_second']} time units later; "
                f"if {second} is processed first, {first} starts at least "
                f"{pair['lag_second_before_first']} time units later"
            )
        else:
            entries.append(f"{first} and {second} share the same machine")
    return ". ".join(entries) + "."


def _machine_group_narrative(ir: dict[str, Any], identity: dict[str, Any]) -> str:
    entries = []
    for machine, operations in ir["machine_groups"].items():
        if not operations:
            continue
        natural = [_natural_operation(key, identity) for key in operations]
        entries.append(f"{machine} is assigned " + ", ".join(natural))
    return ". ".join(entries) + "."


def _precedence_narrative(ir: dict[str, Any], identity: dict[str, Any]) -> str:
    entries = []
    for arc in ir["precedence_arcs"]:
        before = _natural_operation(arc["before"], identity)
        after = _natural_operation(arc["after"], identity)
        entries.append(
            f"{after} cannot start until {before} has finished, requiring at least "
            f"{arc['lag']} time units between their start times"
        )
    return ". ".join(entries) + "."


def _completion_narrative(ir: dict[str, Any], identity: dict[str, Any]) -> str:
    entries = [
        f"the makespan is at least the start time of {_natural_operation(row['key'], identity)} "
        f"plus its processing time of {row['processing_time']}"
        for row in ir["operations"]
    ]
    return "; ".join(entries) + "."


def _binding_data_recap(ir: dict[str, Any], identity: dict[str, Any]) -> str:
    """Render an independently worded final data block.

    The protected evaluation corpus uses a late authoritative clarification.  This
    synthetic recap teaches the general late-block precedence rule while using only
    newly generated parameters and wording.
    """
    by_job: dict[int, list[tuple[int, int]]] = {}
    for row in ir["operations"]:
        job_token, operation_token = row["key"].split("_")
        by_job.setdefault(int(job_token[1:]), []).append(
            (int(operation_token[1:]), int(row["processing_time"]))
        )
    duration_chunks = []
    for job_id, rows in sorted(by_job.items()):
        values = ", ".join(f"O{operation_id}={duration}" for operation_id, duration in sorted(rows))
        duration_chunks.append(f"Job {job_id}: {values}")

    shared_groups = [
        (machine, members) for machine, members in ir["machine_groups"].items() if len(members) >= 2
    ]
    if shared_groups:
        resource_payload = "; ".join(
            f"{machine}: " + ", ".join(_surface_operation(key, identity) for key in members)
            for machine, members in shared_groups
        )
        resource_line = (
            "Complete shared-resource groups: " + resource_payload + ". Expand every "
            "group into all distinct unordered operation pairs."
        )
    elif ir["conflict_pairs"]:
        resource_line = (
            "Complete nonoverlap relation: "
            + _explicit_conflict_text(ir, identity, include_lags=False)
            + ". Only these pairs share capacity."
        )
    else:
        resource_line = (
            "The complete shared-resource relation is empty; every operation is "
            "capacity-independent from operations in other routes."
        )
    return (
        "### Complete scheduling data (binding recap)\n"
        "Use this final block as the complete data contract if any earlier narrative "
        "sounds illustrative or incomplete.\n"
        "Processing times: " + "; ".join(duration_chunks) + ".\n"
        "The only within-job arcs join each operation to its immediately following "
        "operation, using the predecessor processing time as the start-time gap.\n"
        + resource_line
        + " No additional resource conflicts or waiting lags are implied. All start "
        "times are nonnegative, and the minimized makespan bounds every operation completion."
    )


def _surface_variant(instance: dict[str, Any], requested: int | None) -> int:
    if requested is not None:
        if requested not in range(4):
            raise ValueError("surface_variant_id must be in 0..3")
        return requested
    return (
        int(instance["metadata"]["seed"]) + 3 * int(instance["metadata"]["difficulty_rank"])
    ) % 4


def _script_shell_variant(
    exposure_level: str, variant: int, entity: str, operation: str, resource: str
) -> dict[str, str]:
    variants = (
        {
            "operation_intro": "The complete job-by-job operation data and processing times are described below.",
            "precedence": "Use a nonnegative start time for every operation and enforce all consecutive precedence relationships within each job.",
            "machine_capacity": "Operations stated to share the same machine cannot overlap; use one binary ordering decision for each such pair.",
            "objective": "Minimize the makespan, defined as the latest completion time among all operations, and report its optimal value.",
        },
        {
            "operation_intro": "The following paragraphs give the exhaustive operations, durations, and fixed resource relationships for the scheduling instance.",
            "precedence": "Every operation has a nonnegative start time, and each job must follow its stated operation sequence without omitting a predecessor relationship.",
            "machine_capacity": "Each shared machine has unit capacity, so every listed same-machine operation pair requires a binary choice of processing order and no overlap.",
            "objective": "Find the feasible schedule with the smallest makespan, namely the maximum completion time over the full set of operations.",
        },
        {
            "operation_intro": "All job routes and operation processing times for this instance are specified in the natural-language data that follows.",
            "precedence": "Assign nonnegative operation start times and preserve every within-job sequence, allowing a successor to start only after its predecessor completes.",
            "machine_capacity": "Whenever two operations use the same machine, introduce a binary sequencing decision so that exactly one nonoverlapping order is selected.",
            "objective": "The objective is to minimize the overall makespan while ensuring that every operation completion is bounded by it.",
        },
        {
            "operation_intro": "The scheduling data below fully determine each job, its ordered operations, their durations, and the shared-machine relationships.",
            "precedence": "Model one nonnegative start time per operation and include all stated job precedence constraints with the predecessor processing time.",
            "machine_capacity": "No two operations assigned to a common machine may run simultaneously; a binary variable selects their order for every exhaustive conflict pair.",
            "objective": "Minimize the time by which every operation has finished, called the makespan, and return that minimum.",
        },
    )
    return dict(variants[variant])


def _semantic_parts(
    instance: dict[str, Any],
    exposure_level: str,
    surface_variant_id: int,
    shell_overrides: dict[str, str] | None = None,
    identity_profile_id: str | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], str, dict[str, Any]]:
    ir = build_canonical_ir(instance)
    labels = _background(instance)
    entity = labels["entity"]
    operation = labels["operation"]
    resource = labels["resource"]
    contexts = labels.get("contexts", [labels["context"]])
    source_context = contexts[
        (int(instance["metadata"]["seed"]) + surface_variant_id) % len(contexts)
    ]
    overrides = shell_overrides or {}
    representation_profile_id = _representation_profile(instance, exposure_level)
    identity = _identity_bundle(
        instance,
        exposure_level,
        representation_profile_id,
        requested_profile_id=identity_profile_id,
    )
    operation_data = _operation_data(instance, labels, representation_profile_id, identity)
    mode = instance["conflict_mode"]
    machine_group_truth = mode in {"P0_machine_groups", "P5_machine_groups"}
    explicit_truth = not machine_group_truth
    scheduling_pair_mode = mode == "P4_narrative_pairs"
    scheduling_machine_mode = mode == "P5_machine_groups"
    zero_conflict = len(ir["conflict_pairs"]) == 0
    shells: dict[str, str] = {"context": source_context}
    immutable: dict[str, str] = {}
    shells.update(
        {
            "operation_intro": "The complete job-by-job operation data and processing times are described below.",
            "precedence": "Use a nonnegative start time for every operation. Precedence constraints enforce the listed operation sequence within each job.",
            "machine_capacity": "Machine capacity constraints prevent operations sharing the same machine from overlapping, with binary variables determining their order.",
            "objective": "Minimize the makespan, the latest completion time among all operations, and report the optimum.",
        }
    )
    immutable["operation_data"] = operation_data
    immutable["precedence"] = (
        "The exhaustive precedence constraints are as follows. "
        + _precedence_narrative(ir, identity)
    )
    if zero_conflict:
        immutable["machine_capacity"] = (
            "The exhaustive shared-machine set is empty. No operation pair requires a binary sequencing variable or nonoverlap constraint."
        )
    elif scheduling_machine_mode:
        immutable["machine_capacity"] = (
            "The following shared-machine groups are complete. "
            + _machine_group_narrative(ir, identity)
            + f" Derive every distinct unordered operation pair inside each group exactly once. Use one binary ordering variable per derived pair and the stated large constant {ir['big_m']} for the two complementary nonoverlap directions."
        )
    else:
        immutable["machine_capacity"] = (
            "The following shared-machine relationships are exhaustive. "
            + _conflict_narrative(ir, identity, include_lags=True)
            + f" Use one binary ordering variable for each pair and the stated large constant {ir['big_m']} to activate one of the two possible nonoverlapping directions."
        )
    immutable["objective"] = (
        "The makespan must bound every operation completion: "
        + _completion_narrative(ir, identity)
        + " All start times and the makespan are continuous and nonnegative; all ordering variables are binary.\n\n"
        + _binding_data_recap(ir, identity)
    )
    shells.update(
        _script_shell_variant(
            exposure_level, surface_variant_id, str(entity), str(operation), str(resource)
        )
    )
    if explicit_truth:
        shells["operation_intro"] = (
            "The following natural-language job data, durations, and pairwise shared-machine facts are complete."
        )
        shells["machine_capacity"] = (
            "For each stated same-machine pair, use one binary variable to select one of the two nonoverlapping operation orders."
        )
    final_shells = {key: overrides.get(key, value) for key, value in shells.items()}
    blocks = {"context": final_shells["context"]}
    blocks["operation_data"] = (
        final_shells["operation_intro"] + "\n\n" + immutable["operation_data"]
    )
    blocks["precedence"] = final_shells["precedence"]
    if "precedence" in immutable:
        blocks["precedence"] += " " + immutable["precedence"]
    blocks["machine_capacity"] = final_shells["machine_capacity"]
    if "machine_capacity" in immutable:
        blocks["machine_capacity"] += " " + immutable["machine_capacity"]
    blocks["objective"] = final_shells["objective"]
    if "objective" in immutable:
        blocks["objective"] += " " + immutable["objective"]
    return (blocks, final_shells, immutable, representation_profile_id, identity)


def _order_profile(instance: dict[str, Any], requested: str | None) -> tuple[str, list[str]]:
    profiles = load_config("question_order_profiles.json")["profiles"]
    if requested is not None:
        if requested not in profiles:
            raise ValueError(f"unknown order profile: {requested}")
        return requested, list(profiles[requested])
    profile_ids = list(profiles)
    seed = int(instance["metadata"]["seed"])
    rank = int(instance["metadata"]["difficulty_rank"])
    profile_id = profile_ids[(seed + rank) % len(profile_ids)]
    return profile_id, list(profiles[profile_id])


def render_question(
    instance: dict[str, Any],
    exposure_level: str = "EB",
    order_profile_id: str | None = None,
    context: str | None = None,
    shell_overrides: dict[str, str] | None = None,
    surface_variant_id: int | None = None,
    identity_profile_id: str | None = None,
) -> dict[str, Any]:
    descriptor = exposure_descriptor(exposure_level)
    ir = build_canonical_ir(instance)
    profile_id, block_order = _order_profile(instance, order_profile_id)
    variant_id = _surface_variant(instance, surface_variant_id)
    overrides = dict(shell_overrides or {})
    if context is not None:
        overrides["context"] = context
    (
        blocks,
        rewrite_shells,
        immutable_payloads,
        representation_profile_id,
        identity,
    ) = _semantic_parts(
        instance,
        exposure_level,
        variant_id,
        overrides,
        identity_profile_id,
    )
    question = "\n\n".join(blocks[block_id] for block_id in block_order).strip()
    record = {
        "schema_version": "job_shop_question_record_v1",
        "environment_id": instance["environment_id"],
        "environment_version": instance["environment_version"],
        "instance_id": instance["instance_id"],
        "difficulty": instance["difficulty"],
        "conflict_mode": instance["conflict_mode"],
        "compiler_focus": instance["compiler_focus"],
        "canonical_counts": dict(ir["counts"]),
        "exposure_level": exposure_level,
        "surface_rank": int(descriptor["rank"]),
        "surface_name": descriptor["name"],
        "background_profile_id": instance["background_profile_id"],
        "order_profile_id": profile_id,
        "block_order": block_order,
        "surface_variant_id": variant_id,
        "data_representation_profile_id": representation_profile_id,
        "operation_identity_profile_id": identity["profile_id"],
        "operation_identity": identity,
        "semantic_blocks": blocks,
        "rewrite_shells": rewrite_shells,
        "immutable_payloads": immutable_payloads,
        "question": question,
        "hashes": {
            "question_sha256": text_sha256(question),
            "parameter_sha256": ir["parameter_sha256"],
        },
        "training_eligible": True,
        "renderer": {
            "surface_renderer": "script_shells" if not overrides else "controlled_shell_override",
            "sirl_rewritten": bool(shell_overrides),
        },
    }
    try:
        from .validate import validate_question_record
    except ImportError:
        from validate import validate_question_record
    record["validation"] = validate_question_record(record)
    return record
