#!/usr/bin/env python3
"""Canonical response used only for environment tests, never as SFT supervision."""

from __future__ import annotations

from typing import Any

try:
    from .canonical import build_canonical_ir
except ImportError:
    from canonical import build_canonical_ir


def build_reference_code(instance: dict[str, Any]) -> str:
    ir = build_canonical_ir(instance)
    locations = ir["location_ids"]
    current = ir["current_inventory"]
    minimum = ir["minimum_inventory"]
    costs = ir["arc_cost"]
    return f'''import gurobipy as gp
from gurobipy import GRB

locations = {locations!r}
current = {current!r}
minimum = {minimum!r}
cost = {costs!r}
arcs = sorted(cost)

model = gp.Model("inventory_transshipment")
flow = model.addVars(arcs, lb=0.0, vtype=GRB.CONTINUOUS, name="flow")
for i in locations:
    incoming = gp.quicksum(flow[j, i] for j in locations if j != i)
    outgoing = gp.quicksum(flow[i, j] for j in locations if j != i)
    model.addConstr(current[i] + incoming - outgoing >= minimum[i], name=f"balance_{{i}}")
model.setObjective(gp.quicksum(cost[i, j] * flow[i, j] for i, j in arcs), GRB.MINIMIZE)
model.optimize()
if model.Status == GRB.OPTIMAL:
    print(f"Just print the best solution: {{model.ObjVal}}")
'''


def render_reference_response(instance: dict[str, Any]) -> str:
    ir = build_canonical_ir(instance)
    return f'''<think>
The instance has {ir['counts']['locations']} locations and {ir['counts']['directed_arcs']} directed transfer arcs. I will retain one consistent ordered-pair key for every route, use minimum final inventory rather than equality, permit intermediate forwarding, and charge every used directed leg.
</think>
<model>
Sets: locations and all directed ordered pairs of distinct locations.
Parameters: current inventory, minimum final inventory, and directed per-unit route costs.
Decision variables: one nonnegative continuous transfer flow for each directed arc.
Constraints: for every location, current inventory plus incoming flow minus outgoing flow must be at least its minimum inventory; surplus may remain.
Objective: minimize the sum of directed per-unit cost times nonnegative flow over all arcs.
</model>
<python>
```python
{build_reference_code(instance)}```
</python>'''
