#!/usr/bin/env python3
"""Gurobi oracle for the independent Job-shop SFT environment."""

from __future__ import annotations

from typing import Any

try:
    from .canonical import build_canonical_ir
except ImportError:
    from canonical import build_canonical_ir


def solve_instance(instance: dict[str, Any]) -> dict[str, Any]:
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError("gurobipy is required by the Job-shop oracle") from exc

    ir = build_canonical_ir(instance)
    model = gp.Model(f"oracle_{instance['instance_id']}")
    model.Params.OutputFlag = 0
    # Dense pairwise disjunctions can require substantial bound proving even for
    # modest instances.  Keep the formulation identical, but use a bounded local
    # CPU team and tighter numeric tolerances for stable frozen-set oracles.
    model.Params.Threads = 8
    model.Params.MIPFocus = 2
    model.Params.Cuts = 2
    model.Params.FeasibilityTol = 1.0e-9
    model.Params.IntFeasTol = 1.0e-9
    model.Params.OptimalityTol = 1.0e-9
    horizon = float(ir["horizon"])
    big_m = float(ir["big_m"])
    operation_keys = [row["key"] for row in ir["operations"]]
    processing = {row["key"]: float(row["processing_time"]) for row in ir["operations"]}
    conflict_keys = [
        (row["first"], row["second"]) for row in ir["conflict_pairs"]
    ]
    start = model.addVars(
        operation_keys,
        lb=0.0,
        ub=horizon,
        # Durations are integral and an optimal non-preemptive schedule always
        # admits integral starts.  Using that exact oracle property materially
        # strengthens bound proving without changing the continuous SFT model
        # learners are asked to construct.
        vtype=GRB.INTEGER,
        name="start",
    )
    order = model.addVars(conflict_keys, vtype=GRB.BINARY, name="order")
    makespan = model.addVar(
        lb=0.0,
        ub=horizon,
        vtype=GRB.CONTINUOUS,
        name="C_max",
    )
    for arc in ir["precedence_arcs"]:
        model.addConstr(
            start[arc["after"]] >= start[arc["before"]] + arc["lag"],
            name=f"prec_{arc['before']}_{arc['after']}",
        )
    for pair in ir["conflict_pairs"]:
        first = pair["first"]
        second = pair["second"]
        model.addConstr(
            start[second]
            >= start[first]
            + float(pair["lag_first_before_second"])
            - big_m * (1 - order[first, second]),
            name=f"disj_f_{first}_{second}",
        )
        model.addConstr(
            start[first]
            >= start[second]
            + float(pair["lag_second_before_first"])
            - big_m * order[first, second],
            name=f"disj_r_{first}_{second}",
        )
    for key in operation_keys:
        model.addConstr(
            makespan >= start[key] + processing[key],
            name=f"makespan_{key}",
        )
    model.setObjective(makespan, GRB.MINIMIZE)
    model.optimize()
    status_name = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
    }.get(model.Status, str(model.Status))
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"oracle failed for {instance['instance_id']}: {status_name}"
        )
    starts = {key: float(start[key].X) for key in operation_keys}
    orders = {
        f"{first}|{second}": int(round(order[first, second].X))
        for first, second in conflict_keys
    }
    completions = {key: starts[key] + processing[key] for key in operation_keys}
    objective = float(model.ObjVal)
    return {
        "schema_version": "job_shop_oracle_v1",
        "environment_id": instance["environment_id"],
        "environment_version": instance["environment_version"],
        "instance_id": instance["instance_id"],
        "status": status_name,
        "objective_value": objective,
        "answer_value": objective,
        "start_times": starts,
        "completion_times": completions,
        "order_values": orders,
        "horizon": ir["horizon"],
        "model_stats": {
            "variables": int(model.NumVars),
            "constraints": int(model.NumConstrs),
            "binary_variables": len(conflict_keys),
        },
        "parameter_sha256": ir["parameter_sha256"],
    }
