#!/usr/bin/env python3
"""Independent integer min-cost-flow oracle used by the environment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

try:
    from .canonical import build_canonical_ir
except ImportError:
    from canonical import build_canonical_ir


@dataclass
class _Edge:
    destination: int
    reverse: int
    capacity: int
    cost: int
    original_capacity: int


def _add_edge(graph: list[list[_Edge]], source: int, destination: int, capacity: int, cost: int) -> int:
    forward_index = len(graph[source])
    reverse_index = len(graph[destination])
    graph[source].append(_Edge(destination, reverse_index, capacity, cost, capacity))
    graph[destination].append(_Edge(source, forward_index, 0, -cost, 0))
    return forward_index


def _minimum_cost_flow(
    location_count: int,
    surplus: dict[int, int],
    deficit: dict[int, int],
    costs: dict[tuple[int, int], int],
    *,
    direct_only: bool,
) -> tuple[int, dict[tuple[int, int], int]]:
    source_node = location_count
    sink_node = location_count + 1
    graph: list[list[_Edge]] = [[] for _ in range(location_count + 2)]
    route_refs: dict[tuple[int, int], tuple[int, int]] = {}
    total_required = sum(deficit.values())
    route_capacity = max(total_required, 1)
    for (source, destination), cost in sorted(costs.items()):
        if direct_only and not (source in surplus and destination in deficit):
            continue
        edge_index = _add_edge(graph, source, destination, route_capacity, cost)
        route_refs[(source, destination)] = (source, edge_index)
    for location, amount in sorted(surplus.items()):
        _add_edge(graph, source_node, location, amount, 0)
    for location, amount in sorted(deficit.items()):
        _add_edge(graph, location, sink_node, amount, 0)

    sent = 0
    objective = 0
    vertex_count = len(graph)
    while sent < total_required:
        distance = [math.inf] * vertex_count
        previous: list[tuple[int, int] | None] = [None] * vertex_count
        distance[source_node] = 0
        for _ in range(vertex_count - 1):
            changed = False
            for node, edges in enumerate(graph):
                if not math.isfinite(distance[node]):
                    continue
                for edge_index, edge in enumerate(edges):
                    if edge.capacity <= 0:
                        continue
                    candidate = distance[node] + edge.cost
                    if candidate < distance[edge.destination]:
                        distance[edge.destination] = candidate
                        previous[edge.destination] = (node, edge_index)
                        changed = True
            if not changed:
                break
        if not math.isfinite(distance[sink_node]):
            raise RuntimeError("generated transshipment instance is infeasible")
        amount = total_required - sent
        cursor = sink_node
        while cursor != source_node:
            parent = previous[cursor]
            if parent is None:
                raise RuntimeError("broken augmenting path")
            node, edge_index = parent
            amount = min(amount, graph[node][edge_index].capacity)
            cursor = node
        cursor = sink_node
        while cursor != source_node:
            node, edge_index = previous[cursor]  # type: ignore[misc]
            edge = graph[node][edge_index]
            edge.capacity -= amount
            graph[cursor][edge.reverse].capacity += amount
            objective += amount * edge.cost
            cursor = node
        sent += amount

    flows: dict[tuple[int, int], int] = {}
    for arc, (node, edge_index) in route_refs.items():
        edge = graph[node][edge_index]
        used = edge.original_capacity - edge.capacity
        if used:
            flows[arc] = used
    return objective, flows


def solve_instance(instance: dict[str, Any]) -> dict[str, Any]:
    ir = build_canonical_ir(instance)
    n = ir["counts"]["locations"]
    objective, flows = _minimum_cost_flow(
        n, ir["surplus"], ir["deficit"], ir["arc_cost"], direct_only=False
    )
    direct_objective, _ = _minimum_cost_flow(
        n, ir["surplus"], ir["deficit"], ir["arc_cost"], direct_only=True
    )
    incoming = {index: 0 for index in ir["location_ids"]}
    outgoing = {index: 0 for index in ir["location_ids"]}
    for (source, destination), amount in flows.items():
        outgoing[source] += amount
        incoming[destination] += amount
    final_inventory = {
        index: ir["current_inventory"][index] + incoming[index] - outgoing[index]
        for index in ir["location_ids"]
    }
    transshipment_nodes = [
        index for index in ir["location_ids"] if incoming[index] > 0 and outgoing[index] > 0
    ]
    return {
        "schema_version": "inventory_transshipment_oracle_v1",
        "instance_id": instance["instance_id"],
        "parameter_sha256": ir["parameter_sha256"],
        "status": "OPTIMAL",
        "objective_value": objective,
        "direct_only_objective": direct_objective,
        "multi_hop_required": objective < direct_objective,
        "transshipment_nodes": transshipment_nodes,
        "transfers": [
            {"source": source, "destination": destination, "amount": amount}
            for (source, destination), amount in sorted(flows.items())
        ],
        "final_inventory": final_inventory,
        "model_stats": {
            "flow_variables": ir["counts"]["expected_flow_variables"],
            "balance_constraints": ir["counts"]["expected_balance_constraints"],
        },
    }
