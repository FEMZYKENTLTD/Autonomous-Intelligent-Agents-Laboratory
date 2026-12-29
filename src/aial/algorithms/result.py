"""Search results and step traces."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SearchStep:
    """A snapshot taken after one node has been taken from the frontier."""

    number: int
    node: str
    g: float  # path cost (or depth for BFS/DFS) of the node
    h: float  # heuristic estimate (A* only)
    added: tuple[str, ...]  # successors placed on the frontier
    frontier: tuple[tuple[str, float], ...]  # (location, priority) in removal order
    explored: tuple[str, ...]
    note: str = ""


@dataclass
class SearchResult:
    """Outcome and statistics of one search.

    ``expanded`` lists nodes whose successors were generated, in order;
    ``iterations`` counts nodes removed from the frontier (the goal included,
    except for BFS which tests successors as they are generated).
    """

    algorithm: str
    start: str
    goal: str
    found: bool = False
    path: list[str] = field(default_factory=list)
    cost: float = 0.0
    expanded: list[str] = field(default_factory=list)
    generated: int = 0
    iterations: int = 0
    max_frontier: int = 0
    trace: list[SearchStep] = field(default_factory=list)
    message: str = ""

    @property
    def moves(self) -> int:
        return max(0, len(self.path) - 1)

    @property
    def nodes_expanded(self) -> int:
        return len(self.expanded)
