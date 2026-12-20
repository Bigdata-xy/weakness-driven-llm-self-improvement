#!/usr/bin/env python3
"""Private, answer-free relation guidance for capability distillation."""

from __future__ import annotations

from typing import Any

try:
    from .common import load_config
except ImportError:
    from common import load_config


GUIDANCE_LEVELS = ("G3",)


def _select_implementation_profile(canonical_ir: dict[str, Any]) -> str:
    return "C1_tuple_operation_keys"


def _surface_mapping_lines(question_record: dict[str, Any] | None) -> list[str]:
    if not question_record:
        return []
    identity = question_record.get("operation_identity", {})
    aliases = identity.get("aliases", {})
    if not isinstance(aliases, dict) or not aliases:
        return []
    return [
        "Use exactly one globally unique internal operation key. The displayed identity "
        f"contract is: {identity.get('index_contract')}",
        "Create the processing-time mapping first, then use the same key type for start "
        "variables, precedence endpoints, conflict endpoints and makespan bounds.",
    ]


def _counts_line(ir: dict[str, Any]) -> str:
    counts = ir["counts"]
    return (
        "Expected canonical inventory: "
        f"{counts['operations']} operations/start variables, "
        f"{counts['precedence_arcs']} consecutive precedence arcs, "
        f"{counts['conflict_pairs']} conflict binaries, "
        f"{2 * counts['conflict_pairs']} disjunctive rows, and "
        f"{counts['operations']} makespan bounds."
    )


def _tuple_key(key: str) -> str:
    """Render a canonical Jj_Oi key as the tuple operation-key schema."""
    job, operation = key.split("_")
    return f"({int(job[1:])},{int(operation[1:])})"


def _complete_relation_ledger(ir: dict[str, Any]) -> list[str]:
    """Return the exhaustive, question-derived IR ledger used by relation guidance."""
    operations = "; ".join(
        f"({_tuple_key(row['key'])},p={row['processing_time']})" for row in ir["operations"]
    )
    precedence = "; ".join(
        f"({_tuple_key(row['before'])},{_tuple_key(row['after'])},start_gap={row['lag']})"
        for row in ir["precedence_arcs"]
    )
    conflicts = "; ".join(
        f"(({_tuple_key(row['first'])},{_tuple_key(row['second'])}),"
        f"{row['lag_first_before_second']},{row['lag_second_before_first']})"
        for row in ir["conflict_pairs"]
    )
    groups = "; ".join(
        f"{machine}=[{', '.join(_tuple_key(key) for key in members)}]"
        for machine, members in ir["machine_groups"].items()
        if len(members) >= 2
    )
    return [
        "The following is the complete question-derived relation ledger. The active defect "
        "focus is an emphasis only; it never permits omitting another relation family.",
        "Use one internal key schema throughout: every operation key is a zero-based "
        "(job, operation_position) tuple.",
        "Complete fixed-arity operation records (key, processing_time): "
        + (operations or "empty")
        + ".",
        "Complete fixed-arity precedence records (before, after, start_gap): "
        + (precedence or "empty")
        + ". Each start_gap is the complete right-hand-side increment and already equals "
        "the predecessor processing time; never add the processing time a second time.",
        "Complete shared-machine groups: " + (groups or "empty") + ".",
        "Complete fixed-arity conflict records ((first, second), p_first, p_second): "
        + (conflicts or "empty")
        + ".",
        "Consume each precedence record exactly once, each conflict record exactly once, "
        "and each operation record exactly once in the makespan coverage.",
    ]


def _g3_compiler_scaffold() -> list[str]:
    """Answer-free algorithmic scaffold; intentionally omits instance values and reference code."""
    return [
        "Use the fixed-arity ledgers directly: let p map each tuple key to its duration; "
        "let precedence contain (before, after, start_gap); let conflicts contain "
        "((a, b), p_a, p_b). Do not reconstruct these ledgers from prose a second time.",
        "Use exactly these container loops: create s with `for o in p`; compile precedence "
        "with `for before,after,start_gap in precedence`; compile conflicts with "
        "`for (a,b),p_a,p_b in conflicts`. Never iterate over a job-to-route dictionary "
        "and never flatten the nested pair into four outer fields.",
        "For each conflict pair create y[(a,b)] once, then add exactly "
        "s[a]+p_a <= s[b]+M*(1-y[(a,b)]) and s[b]+p_b <= s[a]+M*y[(a,b)].",
        "For every precedence record add s[after] >= s[before] + start_gap, with no "
        "additional p term.",
        "For every (o, duration) in p add Cmax >= s[o]+duration, with Cmax alone on the "
        "left side; never write s[o]+duration >= Cmax. Set the same model's "
        "objective to minimize Cmax, optimize that model, and read ObjVal only when optimal.",
        "The three ledger loops are the only places that add precedence, conflict and makespan "
        "constraints. Do not also handwrite individual constraints before or after those loops.",
        "Immediately before answering, verify len(s), len(precedence), len(y), twice len(y), "
        "and the number of Cmax bounds against the advertised inventory.",
    ]


def _g3_literal_ledger(ir: dict[str, Any]) -> list[str]:
    """Supply executable data literals but no solver, objective value, or schedule."""
    operation_map = (
        "{"
        + ", ".join(
            f"{_tuple_key(row['key'])}: {int(row['processing_time'])}" for row in ir["operations"]
        )
        + "}"
    )
    precedence = (
        "["
        + ", ".join(
            f"({_tuple_key(row['before'])}, {_tuple_key(row['after'])}, {int(row['lag'])})"
            for row in ir["precedence_arcs"]
        )
        + "]"
    )
    conflicts = (
        "["
        + ", ".join(
            f"(({_tuple_key(row['first'])}, {_tuple_key(row['second'])}), "
            f"{int(row['lag_first_before_second'])}, {int(row['lag_second_before_first'])})"
            for row in ir["conflict_pairs"]
        )
        + "]"
    )
    tight_m = sum(int(row["processing_time"]) for row in ir["operations"])
    compiler_scaffold = """model = gp.Model('job_scheduling_model')
model.Params.IntFeasTol = 1e-9
s = {o: model.addVar(lb=0, name=f's_{o[0]}_{o[1]}') for o in p}
y = {(a,b): model.addVar(vtype=GRB.BINARY, name=f'y_{a[0]}_{a[1]}_{b[0]}_{b[1]}') for (a,b),p_a,p_b in conflicts}
Cmax = model.addVar(lb=0, name='Cmax')
for before,after,start_gap in precedence:
    model.addConstr(s[after] >= s[before] + start_gap)
for (a,b),p_a,p_b in conflicts:
    model.addConstr(s[a] + p_a <= s[b] + M*(1-y[(a,b)]))
    model.addConstr(s[b] + p_b <= s[a] + M*y[(a,b)])
for o,duration in p.items():
    model.addConstr(Cmax >= s[o] + duration)
model.setObjective(Cmax, GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f'Just print the best solution: {model.ObjVal}')"""
    return [
        "For this repair attempt only, use the following exact executable data literals. "
        "They contain no optimum, schedule, model construction, constraints, or output code. "
        "Copy their values unchanged into your own program and do not recreate a Cartesian product.",
        f"p = {operation_map}",
        f"precedence = {precedence}",
        f"conflicts = {conflicts}",
        f"M = {tight_m}",
        "Use the tight safe horizon M=sum(p.values()) shown above instead of the loose prose "
        "constant. This avoids the M multiplied by integrality-tolerance loophole on unit-time jobs.",
        "The following answer-free compiler scaffold is the required control flow. Keep the two "
        "conflict constraints inside the same conflict loop, keep the exact variable names, and "
        "place setObjective before optimize: " + compiler_scaffold,
        "Write the surrounding think/model explanation and complete Python response in your own "
        "normal style. Do not print or discuss this private assistance in the response.",
    ]


def _relation_assistance(ir: dict[str, Any], focus: str) -> list[str]:
    """Emphasize one compiler rule without repeating the exhaustive relation ledger."""
    if focus == "F0_precedence_only_negative_control":
        return [
            "Relation type for this item: precedence-only negative control. The same-machine "
            "conflict relation is empty, so do not invent binary ordering relations.",
            "Because the conflict ledger is empty, create zero ordering binaries and zero "
            "disjunctive rows; all other ledger families still apply exactly once.",
        ]
    if focus == "F1_precedence_chain_completion":
        return [
            "Relation type for this item: complete within-job precedence chains.",
            "Compile every precedence record (before, after, start_gap) in the forward direction "
            "s[after] >= s[before] + start_gap. The start_gap already equals the predecessor "
            "duration, so never add p[before] again, place the gap on both sides, or reverse the inequality.",
        ]
    if focus == "F2_machine_group_pair_expansion":
        return [
            "Relation type for this item: complete expansion of shared-machine groups into "
            "unordered conflict pairs.",
            "Create exactly one y[(a,b)] for each listed unordered pair, not for arbitrary "
            "Cartesian products or job-internal precedence pairs. Copy the conflict ledger "
            "exactly once; do not append a second copy after reading the machine groups.",
            "Each conflict row has three outer fields: a nested pair and two durations. The "
            "valid unpacking is `for (a,b),p_a,p_b in conflicts`; use the same (a,b) key for both Big-M rows.",
        ]
    if focus == "F3_directional_disjunction_lags":
        return [
            "Relation type for this item: two complementary temporal directions for every "
            "same-machine pair.",
            "For each fixed-arity ((a,b),p_a,p_b) record, use "
            "s[a]+p_a <= s[b]+M(1-y) and s[b]+p_b <= s[a]+M*y. Never multiply a "
            "processing duration by y and never omit M.",
        ]
    if focus == "F4_operation_key_consistency":
        return [
            "Relation type for this item: stable operation identity across all relation tables.",
            "Create p and s from exactly the tuple-key operation ledger. Precedence and conflict "
            "endpoints must be looked up without reshaping, renumbering, flattening or forming a "
            "job-by-position Cartesian product.",
        ]
    if focus == "F5_makespan_completion":
        return [
            "Relation type for this item: complete operation-to-makespan coverage.",
            "For every operation ledger record add Cmax >= s[o]+p[o], then explicitly set the "
            "same model objective to minimize Cmax before optimize().",
        ]
    if focus == "F6_integrated_compilation":
        return [
            "Relation type for this item: integrated compilation of all relation families.",
            "Compile all three ledgers in one pass: precedence as s[after] >= s[before]+start_gap; "
            "each ((a,b),p_a,p_b) conflict with one y[(a,b)] and two Big-M rows; and every operation "
            "with one Cmax completion bound. Do not re-enumerate or duplicate any ledger.",
        ]
    raise ValueError(f"unknown compiler focus: {focus}")


def build_private_guidance(
    canonical_ir: dict[str, Any],
    strength: str = "G3",
    failure_mode: str | None = None,
    implementation_profile_id: str | None = None,
    question_record: dict[str, Any] | None = None,
    failure_focus: str | None = None,
    compiler_focus: str | None = None,
) -> dict[str, Any]:
    if strength not in GUIDANCE_LEVELS:
        raise ValueError(f"unknown guidance strength: {strength}")
    if failure_mode is not None or failure_focus is not None:
        raise ValueError("Use the fixed guidance policy without failure-conditioned overrides")
    if implementation_profile_id not in (None, "C1_tuple_operation_keys"):
        raise ValueError("Guidance requires tuple operation keys")
    focus = compiler_focus or canonical_ir.get("compiler_focus") or failure_focus
    focus_catalog = load_config("compiler_focus_presets.json")["focuses"]
    if focus not in focus_catalog:
        raise ValueError(f"unknown compiler focus: {focus}")
    profile_id = implementation_profile_id or _select_implementation_profile(canonical_ir)
    profiles = load_config("implementation_profiles.json")["profiles"]
    if profile_id not in profiles:
        raise ValueError(f"unknown implementation profile: {profile_id}")
    lines: list[str] = []
    lines.extend(_surface_mapping_lines(question_record))
    lines.append(_counts_line(canonical_ir))
    lines.append(
        "The counts are an audit target, not a request to change your response style. Do not expose this private assistance in the answer."
    )
    lines.extend(
        [
            f"Targeted compiler defect: {focus_catalog[focus]['target_defect']}.",
            *_complete_relation_ledger(canonical_ir),
            *_relation_assistance(canonical_ir, focus),
            f"Use implementation profile {profile_id}: {profiles[profile_id]['contract']}",
            "Construct normalized operations, precedence arcs and conflict pairs as three separate containers before creating Gurobi objects.",
            "Create start variables only from the normalized operation-key domain; never from a rectangular jobs-by-operation-index product.",
            "For each conflict pair create one binary and both complementary inequalities with the correct endpoint durations. Use one model object through optimize and ObjVal.",
            *_g3_compiler_scaffold(),
        ]
    )
    lines.extend(
        [
            "This is a bounded repair attempt. Rebuild the three containers from the supplied ledger instead of extending or patching the failed model. The scaffold contains no optimum, schedule, or complete reference implementation.",
            *_g3_literal_ledger(canonical_ir),
        ]
    )
    return {
        "schema_version": "job_shop_private_relation_guidance_v1_7",
        "strength": strength,
        "rank": 3,
        "content": "\n".join((f"- {line}" for line in lines)),
        "canonical_counts": dict(canonical_ir["counts"]),
        "conflict_mode": canonical_ir["conflict_mode"],
        "compiler_focus": focus,
        "implementation_profile_id": profile_id,
        "failure_mode": failure_mode,
        "contains_oracle_value": False,
        "contains_optimal_order_or_schedule": False,
        "contains_reference_code": strength == "G3",
        "style_instruction": False,
        "question_type_conditioned": True,
        "relation_information_source": "generated_question_canonical_ir",
        "must_remove_before_sft_serialization": True,
    }
