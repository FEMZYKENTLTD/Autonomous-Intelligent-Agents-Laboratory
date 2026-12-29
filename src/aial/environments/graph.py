"""Weighted location graphs for destination search (Practical Exercise 2)."""

from __future__ import annotations

import math
import re

import networkx as nx

from aial.core.exceptions import ConfigurationError, InvalidNodeError


def natural_key(name: str) -> tuple:
    """Sort ``A2`` before ``A10`` and letters alphabetically (case-insensitive)."""
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name))


def _edge_key(u: str, v: str, directed: bool) -> tuple[str, str]:
    if directed:
        return (u, v)
    return (u, v) if natural_key(u) <= natural_key(v) else (v, u)


class LocationGraph:
    """Named locations with coordinates and non-negative connection costs.

    Neighbours are always reported in natural alphabetical order so that every
    search run is deterministic and reproducible.
    """

    def __init__(self, name: str = "map", directed: bool = False, units: str = "units") -> None:
        self.name = name
        self.directed = directed
        self.units = units
        self._positions: dict[str, tuple[float, float]] = {}
        self._adjacency: dict[str, dict[str, float]] = {}
        self.blocked_nodes: set[str] = set()
        self.blocked_edges: set[tuple[str, str]] = set()

    # -- construction ---------------------------------------------------------------
    def add_node(self, name: str, x: float = 0.0, y: float = 0.0) -> None:
        if not name or not str(name).strip():
            raise ConfigurationError("location names must be non-empty")
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ConfigurationError("coordinates must be finite numbers")
        self._positions[name] = (float(x), float(y))
        self._adjacency.setdefault(name, {})

    def add_edge(self, u: str, v: str, cost: float | None = None) -> None:
        """Connect ``u`` and ``v``. The default cost is their straight-line distance."""
        self._require(u)
        self._require(v)
        if u == v:
            raise ConfigurationError("a location cannot be connected to itself")
        if cost is None:
            cost = math.dist(self._positions[u], self._positions[v])
        if not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            raise ConfigurationError(f"edge cost must be a finite non-negative number, got {cost!r}")
        self._adjacency[u][v] = float(cost)
        if not self.directed:
            self._adjacency[v][u] = float(cost)

    # -- queries ----------------------------------------------------------------------
    def _require(self, name: str) -> None:
        if name not in self._positions:
            raise InvalidNodeError(f"unknown location: {name!r}")

    @property
    def nodes(self) -> list[str]:
        return sorted(self._positions, key=natural_key)

    def __contains__(self, name: str) -> bool:
        return name in self._positions

    def __len__(self) -> int:
        return len(self._positions)

    def position(self, name: str) -> tuple[float, float]:
        self._require(name)
        return self._positions[name]

    def edges(self) -> list[tuple[str, str, float]]:
        seen: set[tuple[str, str]] = set()
        result = []
        for u in self.nodes:
            for v in sorted(self._adjacency[u], key=natural_key):
                key = _edge_key(u, v, self.directed)
                if key not in seen:
                    seen.add(key)
                    result.append((key[0], key[1], self._adjacency[key[0]][key[1]]))
        return result

    def is_blocked(self, u: str, v: str) -> bool:
        return (
            u in self.blocked_nodes
            or v in self.blocked_nodes
            or _edge_key(u, v, self.directed) in self.blocked_edges
        )

    def neighbors(self, name: str) -> list[tuple[str, float]]:
        """Usable (unblocked) connections out of ``name`` in natural order."""
        self._require(name)
        if name in self.blocked_nodes:
            return []
        return [
            (v, self._adjacency[name][v])
            for v in sorted(self._adjacency[name], key=natural_key)
            if not self.is_blocked(name, v)
        ]

    def has_edge(self, u: str, v: str) -> bool:
        return v in self._adjacency.get(u, {})

    def edge_cost(self, u: str, v: str) -> float:
        if not self.has_edge(u, v):
            raise InvalidNodeError(f"there is no connection from {u!r} to {v!r}")
        return self._adjacency[u][v]

    def path_cost(self, path: list[str]) -> float:
        total = 0.0
        for u, v in zip(path, path[1:]):
            if self.is_blocked(u, v):
                raise ConfigurationError(f"route uses a blocked connection {u} - {v}")
            total += self.edge_cost(u, v)
        return total

    # -- obstacles ----------------------------------------------------------------------
    def block_edge(self, u: str, v: str) -> None:
        if not self.has_edge(u, v):
            raise InvalidNodeError(f"there is no connection from {u!r} to {v!r}")
        self.blocked_edges.add(_edge_key(u, v, self.directed))

    def unblock_edge(self, u: str, v: str) -> None:
        self.blocked_edges.discard(_edge_key(u, v, self.directed))

    def block_node(self, name: str) -> None:
        self._require(name)
        self.blocked_nodes.add(name)

    def unblock_node(self, name: str) -> None:
        self.blocked_nodes.discard(name)

    def clear_blocks(self) -> None:
        self.blocked_nodes.clear()
        self.blocked_edges.clear()

    # -- conversion -------------------------------------------------------------------------
    def copy(self) -> LocationGraph:
        clone = LocationGraph(self.name, self.directed, self.units)
        clone._positions = dict(self._positions)
        clone._adjacency = {u: dict(vs) for u, vs in self._adjacency.items()}
        clone.blocked_nodes = set(self.blocked_nodes)
        clone.blocked_edges = set(self.blocked_edges)
        return clone

    def with_unit_costs(self) -> LocationGraph:
        """The same connections with every cost set to 1 (an unweighted graph).

        The new name stops distance tables measured in the original units (such as
        the Romania straight-line table) from being applied to unit costs.
        """
        clone = self.copy()
        clone.name = f"{self.name} (unit costs)"
        clone.units = "steps"
        for u in clone._adjacency:
            for v in clone._adjacency[u]:
                clone._adjacency[u][v] = 1.0
        return clone

    def to_networkx(self, include_blocked: bool = False) -> nx.Graph:
        graph = nx.DiGraph() if self.directed else nx.Graph()
        for name in self.nodes:
            if include_blocked or name not in self.blocked_nodes:
                graph.add_node(name, pos=self._positions[name])
        for u, v, cost in self.edges():
            if include_blocked or not self.is_blocked(u, v):
                graph.add_edge(u, v, weight=cost)
        return graph

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "directed": self.directed,
            "units": self.units,
            "locations": {n: list(self._positions[n]) for n in self.nodes},
            "connections": [[u, v, cost] for u, v, cost in self.edges()],
            "blocked_locations": sorted(self.blocked_nodes, key=natural_key),
            "blocked_connections": sorted([list(e) for e in self.blocked_edges]),
        }

    @classmethod
    def from_dict(cls, data: dict) -> LocationGraph:
        try:
            graph = cls(
                name=str(data.get("name", "custom map")),
                directed=bool(data.get("directed", False)),
                units=str(data.get("units", "units")),
            )
            for name, (x, y) in data["locations"].items():
                graph.add_node(name, x, y)
            for connection in data["connections"]:
                u, v, *cost = connection
                graph.add_edge(u, v, cost[0] if cost else None)
            for name in data.get("blocked_locations", []):
                graph.block_node(name)
            for u, v in data.get("blocked_connections", []):
                graph.block_edge(u, v)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            if isinstance(error, (ConfigurationError, InvalidNodeError)):
                raise
            raise ConfigurationError(f"invalid map data: {error}") from error
        return graph
