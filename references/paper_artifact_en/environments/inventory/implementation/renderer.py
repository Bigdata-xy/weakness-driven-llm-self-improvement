#!/usr/bin/env python3
"""English inventory rendering with immutable numeric payloads."""

from __future__ import annotations

import json
import random
import re
from typing import Any

try:
    from .canonical import build_canonical_ir
    from .common import load_config, normalize_text, object_sha256, text_sha256
    from .protected import audit_protected_separation
except ImportError:
    from canonical import build_canonical_ir
    from common import load_config, normalize_text, object_sha256, text_sha256
    from protected import audit_protected_separation


BACKGROUND_PROFILES = (
    {
        "profile_id": "medical_regions",
        "family": "health_medical",
        "entity": "region",
        "commodity": "medical supply units",
        "context": (
            "A public-health logistics team is balancing medical supplies among several regions "
            "before the next emergency-response period. Some regions hold more than their local "
            "minimum while others require replenishment."
        ),
    },
    {
        "profile_id": "hospital_emergency_stock",
        "family": "health_medical",
        "entity": "hospital",
        "commodity": "emergency supply units",
        "context": (
            "A hospital network is repositioning emergency supplies before a period of unusually "
            "high demand. The hospitals can exchange stock to cover every local preparedness level."
        ),
    },
    {
        "profile_id": "clinic_health_drive",
        "family": "health_medical",
        "entity": "clinic",
        "commodity": "clinical supply units",
        "context": (
            "Several clinics are preparing for a regional health drive and begin with uneven stocks "
            "of essential material. A coordinator may move supplies between the clinics in advance."
        ),
    },
    {
        "profile_id": "healthcare_facilities",
        "family": "health_medical",
        "entity": "facility",
        "commodity": "care supply units",
        "context": (
            "A healthcare authority oversees facilities with unequal inventories of critical care "
            "supplies. Stock can be transferred so each facility reaches its readiness requirement."
        ),
    },
    {
        "profile_id": "vaccine_cities",
        "family": "health_medical",
        "entity": "city",
        "commodity": "vaccine doses",
        "context": (
            "A vaccination program stores doses in several cities whose expected coverage needs "
            "differ. The cold-chain planner can redistribute doses before the campaign starts."
        ),
    },
    {
        "profile_id": "medical_distribution_centers",
        "family": "health_medical",
        "entity": "distribution center",
        "commodity": "treatment supply units",
        "context": (
            "A medical distributor operates several centers with unequal treatment-supply stocks. "
            "The network may rebalance those stocks to support each center's service requirement."
        ),
    },
    {
        "profile_id": "hospital_response_network",
        "family": "health_medical",
        "entity": "hospital",
        "commodity": "response kit units",
        "context": (
            "Hospitals in a response network hold different quantities of emergency kits. The network "
            "planner may transfer kits between hospitals before the response window opens."
        ),
    },
    {
        "profile_id": "clinic_seasonal_readiness",
        "family": "health_medical",
        "entity": "clinic",
        "commodity": "readiness supply units",
        "context": (
            "A group of clinics is preparing for a seasonal demand surge with uneven supply levels. "
            "The health system can move stock between clinics to meet readiness thresholds."
        ),
    },
    {
        "profile_id": "regional_medicine_reserve",
        "family": "health_medical",
        "entity": "region",
        "commodity": "medicine units",
        "context": (
            "A medicine reserve is spread unevenly among administrative regions. Planners need to "
            "reposition units so each region retains enough stock for its projected caseload."
        ),
    },
    {
        "profile_id": "famine_relief_regions",
        "family": "food_relief",
        "entity": "region",
        "commodity": "food packages",
        "context": (
            "A relief organization is balancing food packages among regions affected by a supply "
            "shortage. Shipments between regions can close local gaps before the next delivery cycle."
        ),
    },
    {
        "profile_id": "disaster_food_cities",
        "family": "food_relief",
        "entity": "city",
        "commodity": "food reserve units",
        "context": (
            "Following a severe disruption, several cities have unequal emergency food reserves. "
            "A coordinator can redistribute the reserves so every city reaches a safe level."
        ),
    },
    {
        "profile_id": "district_food_reserves",
        "family": "food_relief",
        "entity": "district",
        "commodity": "food supply units",
        "context": (
            "District food reserves are being prepared for an upcoming difficult season. The current "
            "stocks are uneven, so the districts may exchange supplies before the planning horizon."
        ),
    },
    {
        "profile_id": "community_relief_centers",
        "family": "food_relief",
        "entity": "region",
        "commodity": "relief meal units",
        "context": (
            "A community relief program keeps meal supplies in several regions with different local "
            "requirements. Inventory can be moved between regions to correct the imbalance."
        ),
    },
    {
        "profile_id": "regional_grain_network",
        "family": "food_relief",
        "entity": "region",
        "commodity": "grain units",
        "context": (
            "A regional grain network is redistributing stored supplies before the next demand period. "
            "Each region has a required reserve level and may exchange units with the others."
        ),
    },
    {
        "profile_id": "international_warehouses",
        "family": "general_logistics_resource",
        "entity": "warehouse",
        "commodity": "product units",
        "context": (
            "A logistics company stores one product across international warehouses with uneven stock. "
            "The resource manager can move units among warehouses before customer orders are released."
        ),
    },
    {
        "profile_id": "regional_supply_warehouses",
        "family": "general_logistics_resource",
        "entity": "warehouse",
        "commodity": "supply units",
        "context": (
            "Regional warehouses begin a planning cycle with different quantities of a common supply. "
            "Transfers are available to ensure that each warehouse meets its operating requirement."
        ),
    },
    {
        "profile_id": "service_parts_warehouse",
        "family": "general_logistics_resource",
        "entity": "warehouse",
        "commodity": "replacement parts",
        "context": (
            "A maintenance network keeps replacement parts at separated warehouses. The planner may "
            "rebalance stock between warehouses before field-service operations begin."
        ),
    },
    {
        "profile_id": "urban_resource_cities",
        "family": "general_logistics_resource",
        "entity": "city",
        "commodity": "resource units",
        "context": (
            "Several cities maintain shared emergency resources but their current stocks and local "
            "requirements differ. A central planner can transfer units across the city network."
        ),
    },
    {
        "profile_id": "regional_resource_allocation",
        "family": "general_logistics_resource",
        "entity": "region",
        "commodity": "critical resource units",
        "context": (
            "A critical resource is held across multiple regions in uneven quantities. The operations "
            "team must rebalance the network so every region retains its required amount."
        ),
    },
)


DEFAULT_SHELLS = {
    "inventory_intro": (
        "The following figures give the current stock and the minimum stock that must remain at "
        "every location after all transfers have been completed."
    ),
    "transfer_intro": (
        "Moving one unit along a directed route incurs the listed cost. The complete asymmetric "
        "cost table is given below, with each row naming the route origin."
    ),
    "objective": (
        "Determine the minimum total transfer cost required to make every location meet its stated "
        "minimum inventory."
    ),
    "convention": (
        "Modeling convention: each stated requirement is a minimum final inventory, so surplus may "
        "remain. Costs are directed per-unit costs from the row location to the named destination. "
        "Transfers may pass through intermediate locations, every used leg is charged, and no route "
        "has a capacity limit."
    ),
}


def choose_background(seed: int, profile_id: str | None = None) -> dict[str, str]:
    if profile_id is not None:
        matches = [row for row in BACKGROUND_PROFILES if row["profile_id"] == profile_id]
        if len(matches) != 1:
            raise ValueError(f"unknown background profile: {profile_id}")
        return dict(matches[0])
    return dict(BACKGROUND_PROFILES[random.Random(seed * 7919 + 17).randrange(len(BACKGROUND_PROFILES))])


def default_shell_bundle(
    instance: dict[str, Any],
    background_profile_id: str | None = None,
    natural_need_wording: bool = False,
    exact_need_conflict: bool = False,
) -> dict[str, str]:
    profile = choose_background(int(instance["seed"]), background_profile_id)
    return {
        "context": profile["context"],
        "inventory_intro": (
            "The following figures describe what each location currently has available and what "
            "it needs for the coming period."
            if natural_need_wording
            else DEFAULT_SHELLS["inventory_intro"]
        ),
        "transfer_intro": DEFAULT_SHELLS["transfer_intro"],
        "objective": (
            (
                "Determine the minimum total transfer cost to ensure every location has "
                "exactly the quantity it needs for the coming period."
                if exact_need_conflict
                else (
                    "Determine the minimum total transfer cost needed to ensure every location has "
                    "the quantity it needs for the coming period."
                )
            )
            if natural_need_wording
            else DEFAULT_SHELLS["objective"]
        ),
        "convention": DEFAULT_SHELLS["convention"],
    }


def _label(profile: dict[str, str], index: int) -> str:
    return f"{profile['entity'].title()} {index + 1}"


def render_question(
    instance: dict[str, Any],
    shells: dict[str, str] | None = None,
    background_profile_id: str | None = None,
    explicit_balance_sentence: bool = True,
    natural_need_wording: bool = False,
    exact_need_conflict: bool = False,
) -> tuple[str, dict[str, Any]]:
    if exact_need_conflict and not natural_need_wording:
        raise ValueError("exact_need_conflict requires natural_need_wording")
    shells = dict(
        shells
        or default_shell_bundle(
            instance,
            background_profile_id,
            natural_need_wording=natural_need_wording,
            exact_need_conflict=exact_need_conflict,
        )
    )
    profile = choose_background(int(instance["seed"]), background_profile_id)
    ir = build_canonical_ir(instance)
    labels = {index: _label(profile, index) for index in ir["location_ids"]}
    cost_entity = "center" if profile["entity"] == "distribution center" else profile["entity"]
    cost_labels = {index: f"{cost_entity.title()} {index + 1}" for index in ir["location_ids"]}
    lines = [shells["context"], "", shells["inventory_intro"], ""]
    if instance["surface_mode"] == "P0_combined_inventory_rows":
        for index in ir["location_ids"]:
            if natural_need_wording:
                lines.append(
                    f"- {labels[index]} currently has {ir['current_inventory'][index]} {profile['commodity']} "
                    f"available but needs {ir['minimum_inventory'][index]} units for local use."
                )
            else:
                lines.append(
                    f"- {labels[index]} currently holds {ir['current_inventory'][index]} {profile['commodity']} "
                    f"and must finish with at least {ir['minimum_inventory'][index]} units."
                )
    else:
        lines.append("Current quantities:" if natural_need_wording else "Current inventories:")
        for index in ir["location_ids"]:
            lines.append(
                f"- {labels[index]}: {ir['current_inventory'][index]} {profile['commodity']}."
            )
        lines.extend(
            [
                "",
                (
                    "Needed quantities for the coming period:"
                    if natural_need_wording
                    else "Minimum final-inventory requirements:"
                ),
            ]
        )
        for index in ir["location_ids"]:
            lines.append(
                f"- {labels[index]}: {ir['minimum_inventory'][index]} units needed."
                if natural_need_wording
                else f"- {labels[index]}: at least {ir['minimum_inventory'][index]} units."
            )
    lines.extend(["", shells["transfer_intro"], ""])
    for source in ir["location_ids"]:
        destinations = [destination for destination in ir["location_ids"] if destination != source]
        phrases = [
            f"to {cost_labels[destination]} costs {ir['arc_cost'][source, destination]}"
            for destination in destinations
        ]
        row_text = ", ".join(phrases[:-1]) + f", and {phrases[-1]}"
        lines.append(f"- From {cost_labels[source]}: {row_text}.")
    public_transition_sentence = (
        "Transfers are nonnegative; each location conserves inventory through incoming and outgoing flows."
        if explicit_balance_sentence
        else (
            "A central planner may redistribute units among the listed locations before the next "
            "period begins."
        )
    )
    lines.extend(["", public_transition_sentence])
    lines.extend(["", shells["objective"], "", shells["convention"]])
    question = "\n".join(lines)
    record = {
        "schema_version": "inventory_transshipment_question_record_v1",
        "instance_id": instance["instance_id"],
        "question": question,
        "surface_mode": instance["surface_mode"],
        "background_profile_id": profile["profile_id"],
        "background_family": profile["family"],
        "explicit_balance_sentence": explicit_balance_sentence,
        "natural_need_wording": natural_need_wording,
        "exact_need_conflict": exact_need_conflict,
        "shells": shells,
        "location_labels": labels,
        "immutable_payload_sha256": ir["parameter_sha256"],
        "hashes": {
            "question_sha256": text_sha256(question),
            "shell_bundle_sha256": object_sha256(shells),
        },
    }
    return question, record


def build_rewrite_messages(
    package: dict[str, Any],
    previous_response: str | None = None,
    previous_failures: list[str] | None = None,
) -> list[dict[str, str]]:
    source = package["question_record"]
    maximum_length = int(load_config("surface_limits.json")["question_characters"]["maximum"])
    minimum_length = int(load_config("surface_limits.json")["question_characters"]["minimum"])
    source_shell_characters = sum(len(value) for value in source["shells"].values())
    shell_character_budget = source_shell_characters + maximum_length - len(package["question"])
    shell_character_floor = source_shell_characters + minimum_length - len(package["question"])
    field_ceilings = ", ".join(
        f"{key} <= {len(value)}" for key, value in source["shells"].items()
    )
    word_ceilings = ", ".join(
        f"{key} <= {len(value.split())} words" for key, value in source["shells"].items()
    )
    if len(package["question"]) <= minimum_length + 100:
        structural_length_instruction = (
            "This is a short-table case: write context as exactly three complete sentences, "
            "inventory_intro as exactly two complete sentences, transfer_intro as exactly two "
            "complete sentences, objective as one sentence, and convention as at least four "
            "complete sentences. Do not use sentence fragments or compress these fields."
        )
    elif len(package["question"]) >= maximum_length - 100:
        structural_length_instruction = (
            "This is a long-table case: use at most two concise context sentences, one concise "
            "inventory_intro sentence, one concise transfer_intro sentence, one objective sentence, "
            "and at most three concise convention sentences."
        )
    else:
        structural_length_instruction = (
            "Use complete natural sentences and keep the overall amount of prose close to the source."
        )
    natural_need_instruction = (
        " Outside the convention field, describe the listed target quantities only as what each "
        "location needs or requires for the period. Do not use 'at least', 'must finish', 'minimum "
        "inventory', or 'minimum stock' outside the convention field."
        if source.get("natural_need_wording")
        else ""
    )
    exact_conflict_instruction = (
        " The objective field must retain an 'exact' or 'exactly' description of what locations "
        "need, while the convention field must still state that these needs are minimum final "
        "inventories and surplus may remain."
        if re.search(r"\bexact(?:ly)?\b", source["shells"]["objective"].lower())
        else ""
    )
    prompt = (
        "Rewrite only the five language fields below for a new logistics problem. Preserve their "
        "meaning, do not add any number, location name, cost, answer, formula, code, or solution. "
        "The convention field must still state all five facts in natural language: requirements are "
        "minimum final inventories, extra inventory may remain, costs are directed per unit from row "
        "origin to destination, intermediate routing charges every leg, and routes have no capacity "
        "limit. You may vary the wording but may not omit any fact. "
        f"The combined length of the five output strings must be between {shell_character_floor} and "
        f"{shell_character_budget} characters; both ends of this band are hard rejection gates. Aim "
        f"close to the source total of {source_shell_characters} characters. Per-field length targets "
        f"are: {field_ceilings}. Word-count targets are: {word_ceilings}. "
        + structural_length_instruction
        + " Preserve every required fact. "
        + natural_need_instruction
        + exact_conflict_instruction
        + "Return exactly one JSON object inside <rewrite_json> tags with keys context, inventory_intro, "
        "transfer_intro, objective, convention. Every field must be natural English and materially "
        "different from the source.\n\nSOURCE SHELLS:\n"
        + json.dumps(source["shells"], ensure_ascii=False, indent=2)
    )
    if previous_response is not None:
        prompt += (
            "\n\nYOUR PREVIOUS OUTPUT WAS REJECTED:\n"
            + previous_response
            + "\n\nREJECTION REASONS:\n- "
            + "\n- ".join(previous_failures or ["unspecified validation failure"])
            + "\nReturn a corrected, shorter JSON object with the exact required tags and braces."
        )
    return [
        {
            "role": "system",
            "content": "You rewrite wording while leaving a script-owned mathematical instance unchanged.",
        },
        {"role": "user", "content": prompt},
    ]


def parse_rewrite_response(response: str) -> dict[str, str]:
    match = re.search(r"<rewrite_json>\s*(.*?)\s*</rewrite_json>", response, re.I | re.S)
    if not match:
        raise ValueError("rewrite response is missing <rewrite_json>")
    payload = match.group(1).strip()
    starts_object = payload.startswith("{")
    ends_object = payload.endswith("}")
    if not starts_object and not ends_object:
        # Deterministic syntax-only repair: some base-model generations emit
        # all five valid JSON members inside the required tags but omit both
        # outer braces.  No wording or semantic content is changed here.
        payload = "{" + payload + "}"
    elif starts_object != ends_object:
        raise ValueError("rewrite JSON has only one outer brace")
    value = json.loads(payload)
    expected = {"context", "inventory_intro", "transfer_intro", "objective", "convention"}
    if set(value) != expected or not all(isinstance(value[key], str) for key in expected):
        raise ValueError("rewrite JSON must contain exactly the five required string fields")
    return {key: value[key].strip() for key in sorted(expected)}


def audit_rewrite_bundle(source: dict[str, str], rewritten: dict[str, str]) -> dict[str, Any]:
    errors: list[str] = []
    for key, value in rewritten.items():
        if len(value) < 45:
            errors.append(f"rewrite field is too short: {key}")
        if re.search(r"\d", value):
            errors.append(f"rewrite field contains a digit: {key}")
        if value.lower() == source[key].lower():
            errors.append(f"rewrite field is unchanged: {key}")
        source_words = set(normalize_text(source[key]).split())
        rewritten_words = set(normalize_text(value).split())
        union = source_words | rewritten_words
        overlap = len(source_words & rewritten_words) / len(union) if union else 1.0
        if overlap > 0.78:
            errors.append(f"rewrite field is insufficiently changed: {key} jaccard={overlap:.3f}")
    forbidden = ("optimal cost is", "reference solution", "gurobi code", "canonical ir")
    joined = " ".join(rewritten.values()).lower()
    for cue in forbidden:
        if cue in joined:
            errors.append(f"rewrite leaked forbidden material: {cue}")
    if re.search(r"\bexact(?:ly)?\b", source["objective"].lower()) and not re.search(
        r"\bexact(?:ly)?\b", rewritten["objective"].lower()
    ):
        errors.append("rewritten objective lost the exact-need surface conflict")
    convention = rewritten["convention"].lower()
    semantic_groups = {
        "minimum_final_inventory": (
            "minimum final inventory",
            "minimum inventory",
            "minimum final supply",
            "minimum final stock",
        ),
        "surplus_remains": (
            "surplus",
            "excess",
            "extra inventory",
            "additional inventory",
            "extra may remain",
            "allowing extra",
        ),
        "directed": ("directed", "direction specified", "specified direction"),
        "per_unit": ("per-unit", "per unit"),
        "intermediate": ("intermediate", "intermediaries", "multi-hop"),
        "every_leg": ("leg", "segment"),
        "no_capacity": (
            "no capacity",
            "capacity limit",
            "no limit on the capacity",
            "without capacity",
            "unlimited capacity",
        ),
    }
    for name, cues in semantic_groups.items():
        if not any(cue in convention for cue in cues):
            errors.append(f"rewritten convention lost semantic fact: {name}")
    return {"valid": not errors, "errors": errors}


def audit_question_surface(question: str, instance: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    lower = question.lower()
    length_limits = load_config("surface_limits.json")["question_characters"]
    if not int(length_limits["minimum"]) <= len(question) <= int(length_limits["maximum"]):
        errors.append(f"question length {len(question)} is outside the transfer envelope")
    cue_groups = {
        "minimum_final_inventory": ("minimum final inventory", "at least", "minimum stock"),
        "directed_cost": ("directed", "row location", "route origin"),
        "per_unit": ("per-unit", "one unit", "moving one unit"),
        "intermediate": ("intermediate", "intermediaries", "multi-hop"),
        "surplus": (
            "surplus",
            "excess",
            "surplus may remain",
            "surplus can remain",
            "extra stock may remain",
            "extra stock can remain",
            "extra may remain",
            "allowing extra",
            "excess inventory may remain",
            "excess inventory can remain",
            "remaining stock may stay",
            "need not be transferred",
            "not need to be moved",
            "does not have to be shipped",
        ),
        "no_capacity": (
            "no route",
            "capacity limit",
            "no limit on capacity",
            "no limit on the capacity",
            "uncapacitated",
        ),
    }
    for name, cues in cue_groups.items():
        if not any(cue in lower for cue in cues):
            errors.append(f"missing inventory semantic cue: {name}")
    n = len(instance["locations"])
    if not 4 <= n <= 7:
        errors.append("location count is outside configured location range")
    separation = audit_protected_separation(question)
    errors.extend(separation["errors"])
    return {
        "valid": not errors,
        "errors": errors,
        "question_characters": len(question),
        "protected_separation": separation,
    }
