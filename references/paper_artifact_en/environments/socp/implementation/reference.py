from __future__ import annotations

from typing import Any


def reference_completion(instance: dict[str, Any]) -> str:
    variant = instance["semantic_variant"]
    explanation = {
        "free_t_squared": "A squared constraint with free t is a nonconvex double cone, so the standard Lorentz cone requires nonnegative t.",
        "free_t_squared_reversed": "The narrative direction conflicts with the displayed algebra; the free-t square is a nonconvex double cone, so the displayed standard Lorentz sheet requires nonnegative t.",
        "norm_hard_negative": "The explicit Lorentz norm relation already implies a nonnegative threshold t and must not be reversed.",
        "explicit_t_nonnegative_squared": "The explicitly nonnegative threshold makes the squared relation a valid standard Lorentz cone.",
        "explicit_standard_norm": "The stated standard Lorentz norm uses a nonnegative threshold and needs no semantic repair.",
        "visible_links_only": "The free-t square is a nonconvex double cone; use nonnegative t and only the printed exhaustive links, with no additional hidden equations.",
    }[variant]
    payload = [
        {"B": cone["B"], "d": cone["d"], "a": cone["a"], "beta": cone["beta"]}
        for cone in instance["cones"]
    ]
    code = f'''import gurobipy as gp
from gurobipy import GRB

n = {instance["n"]!r}
c = {instance["c"]!r}
A_eq = {instance["A_eq"]!r}
b_eq = {instance["b_eq"]!r}
cones = {payload!r}

model = gp.Model("socp_reference_quality_only")
model.Params.OutputFlag = 0
x = model.addVars(n, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="x")
for row, rhs in zip(A_eq, b_eq):
    model.addConstr(gp.quicksum(row[i] * x[i] for i in range(n)) == rhs)
y_blocks = []
t_blocks = []
for k, cone in enumerate(cones):
    q = len(cone["d"])
    y = model.addVars(q, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=f"y_{{k}}")
    t = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"t_{{k}}")
    for j in range(q):
        model.addConstr(y[j] == gp.quicksum(cone["B"][j][i] * x[i] for i in range(n)) + cone["d"][j])
    model.addConstr(t == gp.quicksum(cone["a"][i] * x[i] for i in range(n)) + cone["beta"])
    model.addQConstr(gp.quicksum(y[j] * y[j] for j in range(q)) <= t * t)
    y_blocks.append(y)
    t_blocks.append(t)
model.setObjective(gp.quicksum(c[i] * x[i] for i in range(n)), GRB.MINIMIZE)
model.optimize()
if model.Status != GRB.OPTIMAL:
    raise RuntimeError(model.Status)
print("Just print the best solution:", model.ObjVal)
'''
    return (
        f"<think>{explanation} I will also preserve every affine sign, component, block index, and the minimization objective.</think>\n"
        f"<model>{explanation} The x and y variables are unrestricted, while every t is nonnegative; every printed affine link and cone block is included exactly once.</model>\n"
        f"<python>{code}</python>"
    )
