#!/usr/bin/env python3
"""Answer-free relation assistance matched to measured compiler defects."""

from __future__ import annotations

from typing import Any

try:
    from .canonical import build_canonical_ir
except ImportError:
    from canonical import build_canonical_ir


FOCUS_DESCRIPTION = {
    "F0_minimum_inventory_slack": "minimum-inventory lower bounds and permitted surplus",
    "F1_node_balance_direction": "the sign and orientation of each node balance",
    "F2_directed_cost_orientation": "directed row-source cost orientation",
    "F3_complete_arc_domain": "the complete ordered-pair transfer-variable domain",
    "F4_multi_hop_leg_accounting": "multi-hop transfers with every leg charged",
    "F5_index_cost_consistency": "consistent arc keys in variables, balances, and objective costs",
    "F6_integrated_transshipment_compilation": "the complete end-to-end transshipment compiler",
}


def build_relation_assistance(package: dict[str, Any], level: str = "GA1") -> str:
    if level not in {"GA1", "G3"}:
        raise ValueError("assistance level must be GA1 or G3")
    instance = package["instance"]
    ir = build_canonical_ir(instance)
    focus = instance["compiler_focus"]
    lines = [
        f"Answer-free relation ledger for {FOCUS_DESCRIPTION[focus]}:",
        "- Treat every stated need as a lower bound on final inventory; unused surplus may stay put.",
        "- For each location i use: current[i] + sum_j flow[j,i] - sum_j flow[i,j] >= minimum[i].",
        "- A cost in row i and destination j belongs to the ordered arc (i,j), not to (j,i).",
        "- Create a nonnegative transfer variable for every ordered pair of distinct locations.",
        "- Intermediate routing is allowed and each used directed leg contributes its own unit cost.",
    ]
    if focus in {"F0_minimum_inventory_slack", "F1_node_balance_direction", "F6_integrated_transshipment_compilation"}:
        lines.append("- Per-location current-minus-minimum ledger (positive means available slack):")
        for index in ir["location_ids"]:
            lines.append(
                f"  location {index + 1}: {ir['current_inventory'][index]} - "
                f"{ir['minimum_inventory'][index]} = {ir['net_surplus'][index]}"
            )
    if focus in {"F2_directed_cost_orientation", "F5_index_cost_consistency", "F6_integrated_transshipment_compilation"}:
        lines.append(
            "- Keep one ordered arc key (source,destination) unchanged in the variable dictionary, "
            "incoming/outgoing sums, and cost objective."
        )
    if focus == "F4_multi_hop_leg_accounting":
        lines.append(
            "- Do not restrict arcs to initial-surplus/direct-deficit pairs and do not impose "
            "outgoing <= initial inventory; a location may forward units received on another arc."
        )
    if level == "G3":
        current = {index: ir["current_inventory"][index] for index in ir["location_ids"]}
        minimum = {index: ir["minimum_inventory"][index] for index in ir["location_ids"]}
        costs = {
            f"{source},{destination}": ir["arc_cost"][source, destination]
            for source in ir["location_ids"]
            for destination in ir["location_ids"]
            if source != destination
        }
        lines.extend(
            [
                "- Strong fixed-arity data recap; these are input data, not a solution:",
                f"  locations = {ir['location_ids']!r}",
                f"  current = {current!r}",
                f"  minimum = {minimum!r}",
                f"  directed_cost = {costs!r}",
                "- Stable compiler order: create all ordered-arc flows; add exactly one lower-bound "
                "inventory balance per location; set the sum of directed unit cost times flow; optimize.",
            ]
        )
    lines.append(
        "This ledger contains no optimum, transfer plan, objective value, or reference implementation."
    )
    return "\n".join(lines)


def audit_relation_assistance(package: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    for level in ("GA1", "G3"):
        value = build_relation_assistance(package, level)
        lower = value.lower()
        for forbidden in ("optimal cost is", "objective value =", "reference implementation:"):
            if forbidden in lower:
                errors.append(f"{level} leaked forbidden cue: {forbidden}")
        if "current[i] + sum_j flow[j,i] - sum_j flow[i,j] >= minimum[i]" not in value:
            errors.append(f"{level} omitted the canonical balance")
    return {"valid": not errors, "errors": errors}
