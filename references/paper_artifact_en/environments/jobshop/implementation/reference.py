#!/usr/bin/env python3
"""Profile-diverse, executable reference utilities for environment validation."""

from __future__ import annotations

from typing import Any

try:
    from .canonical import build_canonical_ir
    from .common import load_config
    from .solver import solve_instance
except ImportError:
    from canonical import build_canonical_ir
    from common import load_config
    from solver import solve_instance


def implementation_profile_catalog() -> dict[str, Any]:
    return load_config("implementation_profiles.json")


def implementation_profile_ids() -> tuple[str, ...]:
    return tuple(implementation_profile_catalog()["selection_mix"])


def _payload(ir: dict[str, Any]) -> tuple[
    list[str],
    dict[str, int],
    list[tuple[str, str, int]],
    list[tuple[str, str, int, int]],
]:
    operations = [row["key"] for row in ir["operations"]]
    processing = {row["key"]: int(row["processing_time"]) for row in ir["operations"]}
    precedence = [
        (row["before"], row["after"], int(row["lag"]))
        for row in ir["precedence_arcs"]
    ]
    conflicts = [
        (
            row["first"],
            row["second"],
            int(row["lag_first_before_second"]),
            int(row["lag_second_before_first"]),
        )
        for row in ir["conflict_pairs"]
    ]
    return operations, processing, precedence, conflicts


def _preamble(model_name: str) -> str:
    return f'''model = gp.Model({model_name!r})
model.Params.OutputFlag = 0
model.Params.IntFeasTol = 1e-9
model.Params.FeasibilityTol = 1e-9'''


def build_reference_code_from_ir(
    ir: dict[str, Any], implementation_profile_id: str = "C0_scalar_conflict_ids"
) -> str:
    catalog = implementation_profile_catalog()
    if implementation_profile_id not in catalog["profiles"]:
        raise ValueError(f"unknown implementation profile: {implementation_profile_id}")
    operations, processing, precedence, conflicts = _payload(ir)
    H = int(ir["big_m"])

    if implementation_profile_id == "C0_scalar_conflict_ids":
        conflict_rows = [
            (f"K{index}", first, second, lag_ab, lag_ba)
            for index, (first, second, lag_ab, lag_ba) in enumerate(conflicts)
        ]
        return f'''import gurobipy as gp
from gurobipy import GRB

operations = {operations!r}
processing = {processing!r}
precedence = {precedence!r}
conflicts = {conflict_rows!r}
H = {H}
{_preamble("job_shop_scalar_conflict_ids")}
start = model.addVars(operations, lb=0.0, vtype=GRB.CONTINUOUS, name="start")
conflict_ids = [row[0] for row in conflicts]
order = model.addVars(conflict_ids, vtype=GRB.BINARY, name="order")
C_max = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="C_max")
for before, after, lag in precedence:
    model.addConstr(start[after] >= start[before] + lag)
for conflict_id, first, second, lag_ab, lag_ba in conflicts:
    model.addConstr(start[second] >= start[first] + lag_ab - H * (1 - order[conflict_id]))
    model.addConstr(start[first] >= start[second] + lag_ba - H * order[conflict_id])
for key in operations:
    model.addConstr(C_max >= start[key] + processing[key])
model.setObjective(C_max, GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f"Just print the best solution: {{model.ObjVal}}")
'''

    if implementation_profile_id == "C1_tuple_operation_keys":
        tuple_for = {
            key: tuple(int(token[1:]) for token in key.split("_"))
            for key in operations
        }
        tuple_processing = {tuple_for[key]: value for key, value in processing.items()}
        tuple_precedence = [
            (tuple_for[before], tuple_for[after], lag)
            for before, after, lag in precedence
        ]
        tuple_conflicts = [
            (f"K{index}", tuple_for[first], tuple_for[second], lag_ab, lag_ba)
            for index, (first, second, lag_ab, lag_ba) in enumerate(conflicts)
        ]
        tuple_operations = [tuple_for[key] for key in operations]
        return f'''import gurobipy as gp
from gurobipy import GRB

operations = {tuple_operations!r}
processing = {tuple_processing!r}
precedence = {tuple_precedence!r}
conflicts = {tuple_conflicts!r}
H = {H}
{_preamble("job_shop_tuple_operations")}
start = model.addVars(operations, lb=0.0, vtype=GRB.CONTINUOUS, name="start")
order = model.addVars([row[0] for row in conflicts], vtype=GRB.BINARY, name="order")
C_max = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="C_max")
for before, after, lag in precedence:
    model.addConstr(start[after] >= start[before] + lag)
for conflict_id, first, second, lag_ab, lag_ba in conflicts:
    model.addConstr(start[second] >= start[first] + lag_ab - H * (1 - order[conflict_id]))
    model.addConstr(start[first] >= start[second] + lag_ba - H * order[conflict_id])
for operation in operations:
    model.addConstr(C_max >= start[operation] + processing[operation])
model.setObjective(C_max, GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f"Just print the best solution: {{model.ObjVal}}")
'''

    if implementation_profile_id == "C2_integer_index_named_vars":
        index_for = {key: index for index, key in enumerate(operations)}
        records = [
            {"id": index_for[key], "key": key, "duration": processing[key]}
            for key in operations
        ]
        indexed_precedence = [
            (index_for[before], index_for[after], lag)
            for before, after, lag in precedence
        ]
        indexed_conflicts = [
            (f"K{index}", index_for[first], index_for[second], lag_ab, lag_ba)
            for index, (first, second, lag_ab, lag_ba) in enumerate(conflicts)
        ]
        return f'''import gurobipy as gp
from gurobipy import GRB

operation_records = {records!r}
precedence = {indexed_precedence!r}
conflicts = {indexed_conflicts!r}
H = {H}
{_preamble("job_shop_integer_internal_indices")}
start = {{row["id"]: model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"start_{{row['key']}}") for row in operation_records}}
duration = {{row["id"]: row["duration"] for row in operation_records}}
order = {{row[0]: model.addVar(vtype=GRB.BINARY, name=f"order_{{row[0]}}") for row in conflicts}}
C_max = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="C_max")
for before, after, lag in precedence:
    model.addConstr(start[after] >= start[before] + lag)
for conflict_id, first, second, lag_ab, lag_ba in conflicts:
    model.addConstr(start[second] >= start[first] + lag_ab - H * (1 - order[conflict_id]))
    model.addConstr(start[first] >= start[second] + lag_ba - H * order[conflict_id])
for operation_id in start:
    model.addConstr(C_max >= start[operation_id] + duration[operation_id])
model.setObjective(C_max, GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f"Just print the best solution: {{model.ObjVal}}")
'''

    if implementation_profile_id == "C3_nested_job_dictionaries":
        jobs: dict[int, list[tuple[int, int]]] = {}
        for key in operations:
            job_token, operation_token = key.split("_")
            jobs.setdefault(int(job_token[1:]), []).append(
                (int(operation_token[1:]), processing[key])
            )
        conflict_rows = [
            (f"K{index}", first, second, lag_ab, lag_ba)
            for index, (first, second, lag_ab, lag_ba) in enumerate(conflicts)
        ]
        return f'''import gurobipy as gp
from gurobipy import GRB

jobs = {jobs!r}
precedence = {precedence!r}
conflicts = {conflict_rows!r}
H = {H}
{_preamble("job_shop_nested_job_dictionaries")}
start = {{}}
duration = {{}}
by_key = {{}}
for job_id, operations in jobs.items():
    start[job_id] = {{}}
    for operation_id, processing_time in operations:
        key = f"J{{job_id}}_O{{operation_id}}"
        start[job_id][operation_id] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"start_{{key}}")
        by_key[key] = start[job_id][operation_id]
        duration[key] = processing_time
order = {{row[0]: model.addVar(vtype=GRB.BINARY, name=f"order_{{row[0]}}") for row in conflicts}}
C_max = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="C_max")
for before, after, lag in precedence:
    model.addConstr(by_key[after] >= by_key[before] + lag)
for conflict_id, first, second, lag_ab, lag_ba in conflicts:
    model.addConstr(by_key[second] >= by_key[first] + lag_ab - H * (1 - order[conflict_id]))
    model.addConstr(by_key[first] >= by_key[second] + lag_ba - H * order[conflict_id])
for key, variable in by_key.items():
    model.addConstr(C_max >= variable + duration[key])
model.setObjective(C_max, GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f"Just print the best solution: {{model.ObjVal}}")
'''

    if implementation_profile_id == "C4_record_driven":
        operation_records = [
            {"key": key, "duration": processing[key]} for key in operations
        ]
        conflict_records = [
            {
                "id": f"K{index}",
                "first": first,
                "second": second,
                "lag_ab": lag_ab,
                "lag_ba": lag_ba,
            }
            for index, (first, second, lag_ab, lag_ba) in enumerate(conflicts)
        ]
        return f'''import gurobipy as gp
from gurobipy import GRB

operation_records = {operation_records!r}
precedence_records = {precedence!r}
conflict_records = {conflict_records!r}
H = {H}
{_preamble("job_shop_record_driven")}
start = {{row["key"]: model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"start_{{row['key']}}") for row in operation_records}}
order = {{row["id"]: model.addVar(vtype=GRB.BINARY, name=f"order_{{row['id']}}") for row in conflict_records}}
C_max = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="C_max")
for before, after, lag in precedence_records:
    model.addConstr(start[after] >= start[before] + lag)
for row in conflict_records:
    model.addConstr(start[row["second"]] >= start[row["first"]] + row["lag_ab"] - H * (1 - order[row["id"]]))
    model.addConstr(start[row["first"]] >= start[row["second"]] + row["lag_ba"] - H * order[row["id"]])
for row in operation_records:
    model.addConstr(C_max >= start[row["key"]] + row["duration"])
model.setObjective(C_max, GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f"Just print the best solution: {{model.ObjVal}}")
'''

    pair_keys = [(first, second) for first, second, _, _ in conflicts]
    return f'''import gurobipy as gp
from gurobipy import GRB

operations = {operations!r}
processing = {processing!r}
precedence = {precedence!r}
conflicts = {conflicts!r}
H = {H}
{_preamble("job_shop_pair_tuple_binaries")}
start = model.addVars(operations, lb=0.0, vtype=GRB.CONTINUOUS, name="start")
pair_keys = {pair_keys!r}
assert len(pair_keys) == len(set(pair_keys))
order = model.addVars(pair_keys, vtype=GRB.BINARY, name="order")
C_max = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="C_max")
for before, after, lag in precedence:
    model.addConstr(start[after] >= start[before] + lag)
for first, second, lag_ab, lag_ba in conflicts:
    model.addConstr(start[second] >= start[first] + lag_ab - H * (1 - order[first, second]))
    model.addConstr(start[first] >= start[second] + lag_ba - H * order[first, second])
for key in operations:
    model.addConstr(C_max >= start[key] + processing[key])
model.setObjective(C_max, GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f"Just print the best solution: {{model.ObjVal}}")
'''


def build_reference_code(
    instance: dict[str, Any], implementation_profile_id: str = "C0_scalar_conflict_ids"
) -> str:
    return build_reference_code_from_ir(
        build_canonical_ir(instance), implementation_profile_id
    )


def render_reference_response(
    instance: dict[str, Any],
    oracle: dict[str, Any] | None = None,
    implementation_profile_id: str = "C0_scalar_conflict_ids",
) -> str:
    ir = build_canonical_ir(instance)
    oracle = oracle or solve_instance(instance)
    mode = ir["conflict_mode"]
    conflict_rule = (
        "derive the complete unordered pair set from each fixed-machine group"
        if mode in {"P0_machine_groups", "P5_machine_groups"}
        else "use exactly the explicitly stated unique conflict pairs without inventing a clique"
    )
    profile = implementation_profile_catalog()["profiles"][implementation_profile_id]
    model_lines = [
        "Sets: operations, precedence arcs and conflict pairs are kept as separate indexed objects.",
        "Parameters: processing times and all lags remain numeric; H is the safe Big-M supplied by the instance.",
        "Decision variables: one nonnegative continuous start per operation, one binary order per conflict pair, and nonnegative C_max.",
        "Constraints: every precedence arc, both complementary disjunctions for every conflict pair, and one makespan bound per operation.",
        "Objective: minimize C_max.",
    ]
    think_lines = [
        f"The instance has {ir['counts']['operations']} operations, {ir['counts']['precedence_arcs']} precedence arcs, and {ir['counts']['conflict_pairs']} conflict pairs.",
        f"I will {conflict_rule}.",
        f"Implementation profile {implementation_profile_id}: {profile['contract']}",
        "I will verify the surface-to-internal mapping and keep every variable lookup consistent.",
        "The objective will be computed only by executing and optimizing the constructed model.",
    ]
    return (
        "<think>\n"
        + "\n".join(think_lines)
        + "\n</think>\n<model>\n"
        + "\n".join(model_lines)
        + "\n</model>\n<python>\n```python\n"
        + build_reference_code(instance, implementation_profile_id)
        + "```\n</python>"
    )
