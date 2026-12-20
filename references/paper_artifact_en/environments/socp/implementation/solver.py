from __future__ import annotations

from typing import Any

import gurobipy as gp
from gurobipy import GRB


def solve(instance: dict[str, Any], *, standard_convex: bool) -> dict[str, Any]:
    model = gp.Model("socp_semantic_oracle")
    model.Params.OutputFlag = 0
    if not standard_convex:
        model.Params.NonConvex = 2
    n = int(instance["n"])
    x = model.addVars(n, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="x")
    for row, rhs in zip(instance["A_eq"], instance["b_eq"], strict=True):
        model.addConstr(gp.quicksum(row[i] * x[i] for i in range(n)) == rhs)
    cone_variables: list[tuple[Any, Any]] = []
    for k, cone in enumerate(instance["cones"]):
        q = len(cone["d"])
        y = model.addVars(q, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=f"y_{k}")
        t = model.addVar(
            lb=0.0 if standard_convex else -GRB.INFINITY,
            vtype=GRB.CONTINUOUS,
            name=f"t_{k}",
        )
        for j in range(q):
            model.addConstr(
                y[j]
                == gp.quicksum(cone["B"][j][i] * x[i] for i in range(n))
                + cone["d"][j]
            )
        model.addConstr(
            t
            == gp.quicksum(cone["a"][i] * x[i] for i in range(n))
            + cone["beta"]
        )
        model.addQConstr(gp.quicksum(y[j] * y[j] for j in range(q)) <= t * t)
        cone_variables.append((y, t))
    model.setObjective(gp.quicksum(instance["c"][i] * x[i] for i in range(n)), GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"oracle solve status={model.Status}, standard_convex={standard_convex}")
    return {
        "status": "optimal",
        "objective": float(model.ObjVal),
        "x": [float(x[i].X) for i in range(n)],
        "cones": [
            {
                "y": [float(y[j].X) for j in range(len(instance["cones"][k]["d"]))],
                "t": float(t.X),
            }
            for k, (y, t) in enumerate(cone_variables)
        ],
    }
