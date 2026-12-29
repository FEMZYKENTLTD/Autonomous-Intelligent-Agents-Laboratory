"""The internal state of model-based agents.

The model is built *only* from percepts. It records which rooms have been
discovered, which exits are open, the last observed dirt level of each room,
floor costs, visit counts and the movement history. It never sees the true
environment, so it can be wrong (for example after dirt re-appears elsewhere).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from heapq import heappop, heappush

from aial.core.actions import MOVES, Action, Position, default_label
from aial.core.percept import Percept

DEFAULT_FLOOR_COST = 1.0


@dataclass
class KnownCell:
    """What the agent currently believes about one room."""

    dirt_level: int | None = None  # None: never observed
    explored: bool = False  # exits observed (the agent knows what lies next to it)
    floor_cost: float | None = None
    visits: int = 0
    last_seen: int | None = None
    exits: set[Action] = field(default_factory=set)


class WorldModel:
    """Incrementally built map of the building."""

    def __init__(self) -> None:
        self.cells: dict[Position, KnownCell] = {}
        self.blocked: set[tuple[Position, Action]] = set()
        self.position: Position | None = None
        self.history: list[Position] = []
        self.previous_percept: Percept | None = None
        self.changes: list[str] = []

    # -- state update ---------------------------------------------------------------
    def update(self, percept: Percept, label: Callable[[Position], str] = default_label) -> list[str]:
        """Fold a percept into the model and return a description of what changed."""
        changes: list[str] = []
        for position, observation in percept.cells.items():
            known = self.cells.get(position)
            if known is None:
                known = self.cells[position] = KnownCell()
                changes.append(f"discovered room {label(position)}")
            level = observation.dirt_level
            if known.dirt_level != level:
                status = "dirty" if level else "clean"
                if known.dirt_level is None:
                    changes.append(f"{label(position)} observed {status}")
                else:
                    changes.append(f"{label(position)} changed to {status} (level {level})")
                known.dirt_level = level
            if observation.floor_cost is not None:
                known.floor_cost = observation.floor_cost
            known.last_seen = percept.step
            if observation.open_moves is not None:
                known.explored = True
                self._update_exits(position, observation.open_moves, label, changes)

        if percept.position != self.position:
            self.position = percept.position
            self.history.append(percept.position)
            self.cells[percept.position].visits += 1
        self.previous_percept = percept
        self.changes = changes
        return changes

    def _update_exits(
        self,
        position: Position,
        open_moves: tuple[Action, ...],
        label: Callable[[Position], str],
        changes: list[str],
    ) -> None:
        here = self.cells[position]
        for move in MOVES:
            target = move.apply(position)
            if move in open_moves:
                if move not in here.exits:
                    here.exits.add(move)
                    if target not in self.cells:
                        self.cells[target] = KnownCell()
                        changes.append(f"discovered room {label(target)}")
                    self.cells[target].exits.add(move.opposite)
                self.blocked.discard((position, move))
                self.blocked.discard((target, move.opposite))
            else:
                if move in here.exits:
                    here.exits.discard(move)
                    if target in self.cells:
                        self.cells[target].exits.discard(move.opposite)
                    changes.append(f"exit {move.value} from {label(position)} is now blocked")
                self.blocked.add((position, move))

    # -- queries ------------------------------------------------------------------------
    def dirt(self, position: Position) -> int | None:
        cell = self.cells.get(position)
        return None if cell is None else cell.dirt_level

    def floor_cost(self, position: Position) -> float:
        cell = self.cells.get(position)
        if cell is None or cell.floor_cost is None:
            return DEFAULT_FLOOR_COST
        return cell.floor_cost

    def visited(self, position: Position) -> bool:
        cell = self.cells.get(position)
        return cell is not None and cell.visits > 0

    def explored(self, position: Position) -> bool:
        cell = self.cells.get(position)
        return cell is not None and cell.explored

    def needs_attention(self, position: Position) -> bool:
        """True if a room is unchecked, believed dirty or not yet explored."""
        level = self.dirt(position)
        return level is None or level > 0 or not self.explored(position)

    def confirmed_clean(self, position: Position) -> bool:
        return not self.needs_attention(position)

    def status(self, position: Position) -> str:
        level = self.dirt(position)
        if level is None:
            return "unknown"
        return "dirty" if level else "clean"

    def neighbors(self, position: Position) -> list[tuple[Action, Position]]:
        cell = self.cells.get(position)
        if cell is None:
            return []
        return [(move, move.apply(position)) for move in MOVES if move in cell.exits]

    def known_dirty(self) -> list[Position]:
        return sorted(p for p, c in self.cells.items() if c.dirt_level)

    def distances(self, start: Position) -> dict[Position, int]:
        """Number of moves from ``start`` to every reachable known room (BFS)."""
        depth = {start: 0}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for _, nxt in self.neighbors(cell):
                if nxt not in depth:
                    depth[nxt] = depth[cell] + 1
                    queue.append(nxt)
        return depth

    def path(self, start: Position, predicate: Callable[[Position], bool]) -> list[Position] | None:
        """Fewest-moves route (BFS over known exits) from ``start`` to the nearest match.

        The returned list excludes ``start`` itself; it is empty if ``start``
        already satisfies ``predicate`` and ``None`` if no known room does.
        """
        if predicate(start):
            return []
        parents: dict[Position, Position] = {}
        seen = {start}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for _, nxt in self.neighbors(cell):
                if nxt in seen:
                    continue
                seen.add(nxt)
                parents[nxt] = cell
                if predicate(nxt):
                    route = [nxt]
                    while parents[route[-1]] != start:
                        route.append(parents[route[-1]])
                    return route[::-1]
                queue.append(nxt)
        return None

    def cheapest_routes(
        self, start: Position
    ) -> tuple[dict[Position, float], dict[Position, int], dict[Position, Position]]:
        """Dijkstra over known exits using floor costs (energy) as edge weights.

        Returns (energy cost, number of moves, parent) for every reachable room.
        Ties are broken by fewer moves, then by room position.
        """
        cost: dict[Position, float] = {start: 0.0}
        moves: dict[Position, int] = {start: 0}
        parent: dict[Position, Position] = {}
        frontier: list[tuple[float, int, Position]] = [(0.0, 0, start)]
        done: set[Position] = set()
        while frontier:
            g, steps, cell = heappop(frontier)
            if cell in done:
                continue
            done.add(cell)
            for _, nxt in self.neighbors(cell):
                candidate = (g + self.floor_cost(nxt), steps + 1)
                if nxt not in cost or candidate < (cost[nxt], moves[nxt]):
                    cost[nxt], moves[nxt] = candidate
                    parent[nxt] = cell
                    heappush(frontier, (candidate[0], candidate[1], nxt))
        return cost, moves, parent

    def reachable_attention(self) -> list[Position]:
        """Rooms (including the current one) that still need attention and are reachable."""
        if self.position is None:
            return []
        seen = {self.position}
        queue = deque([self.position])
        pending = []
        while queue:
            cell = queue.popleft()
            if self.needs_attention(cell):
                pending.append(cell)
            for _, nxt in self.neighbors(cell):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return sorted(pending)

    def unreachable_attention(self) -> list[Position]:
        reachable = set(self.reachable_attention())
        return sorted(p for p in self.cells if self.needs_attention(p) and p not in reachable)

    def summary(self, label: Callable[[Position], str] = default_label) -> dict:
        ordered = sorted(self.cells)
        return {
            "position": None if self.position is None else label(self.position),
            "rooms_discovered": len(ordered),
            "rooms_visited": sum(1 for p in ordered if self.visited(p)),
            "known_clean": [label(p) for p in ordered if self.status(p) == "clean"],
            "known_dirty": [label(p) for p in ordered if self.status(p) == "dirty"],
            "unchecked": [label(p) for p in ordered if self.status(p) == "unknown"],
            "unexplored": [label(p) for p in ordered if not self.explored(p)],
            "movement_history": [label(p) for p in self.history[-20:]],
            "last_changes": list(self.changes),
        }
