"""Heuristic functions for A* and an exact admissibility/consistency check.

A heuristic h is *admissible* if h(n) never exceeds the true cheapest cost
h*(n) from n to the goal, and *consistent* if h(u) <= c(u, v) + h(v) for every
connection. The geometric heuristics scale distances by the smallest
cost-per-unit-distance of any connection, which makes them consistent on any
graph with non-negative costs (by the triangle inequality).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import networkx as nx

from aial.core.exceptions import ConfigurationError
from aial.environments.graph import LocationGraph
from aial.environments.maps import ROMANIA_SLD_TO_BUCHAREST

Heuristic = Callable[[str], float]
OVERESTIMATE_FACTOR = 3.0

HEURISTIC_TITLES = {
    "euclidean": "Scaled straight-line distance (admissible)",
    "manhattan": "Scaled Manhattan distance (admissible)",
    "textbook": "Textbook straight-line table to Bucharest (admissible)",
    "zero": "h = 0 (A* behaves like UCS)",
    "overestimate": f"{OVERESTIMATE_FACTOR:g}x straight-line (inadmissible, for demonstration)",
}


def _scale(graph: LocationGraph, distance: Callable) -> float:
    ratios = []
    for u, v, cost in graph.edges():
        length = distance(graph.position(u), graph.position(v))
        if length > 0:
            ratios.append(cost / length)
    return min(ratios, default=0.0)


def _manhattan(a: tuple[float, float], b: tuple[float, float]) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _geometric(graph: LocationGraph, goal: str, distance: Callable, factor: float) -> Heuristic:
    scale = _scale(graph, distance) * factor
    target = graph.position(goal)
    return lambda node: scale * distance(graph.position(node), target)


def make_heuristic(name: str, graph: LocationGraph, goal: str) -> Heuristic:
    """Build the heuristic ``name`` for searches towards ``goal``."""
    graph.position(goal)  # validates the destination
    if name == "zero":
        return lambda node: 0.0
    if name == "euclidean":
        return _geometric(graph, goal, math.dist, 1.0)
    if name == "manhattan":
        return _geometric(graph, goal, _manhattan, 1.0)
    if name == "overestimate":
        return _geometric(graph, goal, math.dist, OVERESTIMATE_FACTOR)
    if name == "textbook":
        if goal != "Bucharest" or not all(n in ROMANIA_SLD_TO_BUCHAREST for n in graph.nodes):
            raise ConfigurationError(
                "the textbook table only gives distances to Bucharest on the Romania map"
            )
        return lambda node: float(ROMANIA_SLD_TO_BUCHAREST[node])
    raise ConfigurationError(f"unknown heuristic {name!r}; choose from {list(HEURISTIC_TITLES)}")


@dataclass
class HeuristicReport:
    admissible: bool
    consistent: bool
    nodes_checked: int
    violations: list[tuple[str, float, float]] = field(default_factory=list)  # node, h, h*
    inconsistent_edges: list[tuple[str, str]] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if not self.admissible:
            return "inadmissible - A* may return a suboptimal route"
        if not self.consistent:
            return "admissible but inconsistent - optimal because nodes can be re-opened"
        return "admissible and consistent - A* is optimal here"


def analyse_heuristic(graph: LocationGraph, goal: str, heuristic: Heuristic) -> HeuristicReport:
    """Check admissibility and consistency exactly, against Dijkstra's true costs."""
    network = graph.to_networkx()
    violations: list[tuple[str, float, float]] = []
    checked = 0
    if goal in network:
        reverse = network.reverse() if graph.directed else network
        true_cost = nx.single_source_dijkstra_path_length(reverse, goal, weight="weight")
        for node, best in true_cost.items():
            checked += 1
            estimate = heuristic(node)
            if estimate > best + 1e-9:
                violations.append((node, estimate, best))
    inconsistent = []
    for u, v, data in network.edges(data=True):
        directions = [(u, v)] if graph.directed else [(u, v), (v, u)]
        for a, b in directions:
            if heuristic(a) > data["weight"] + heuristic(b) + 1e-9:
                inconsistent.append((a, b))
    if abs(heuristic(goal)) > 1e-9:
        violations.append((goal, heuristic(goal), 0.0))
    return HeuristicReport(
        admissible=not violations,
        consistent=not inconsistent,
        nodes_checked=checked,
        violations=sorted(violations),
        inconsistent_edges=sorted(inconsistent),
    )
