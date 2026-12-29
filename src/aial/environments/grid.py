"""Static building geometry: rooms on a grid, walls, obstacles and floor types."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, replace
from functools import cached_property

from aial.core.actions import MOVES, Action, Position, default_label
from aial.core.exceptions import ConfigurationError

MAX_SIDE = 30
HARD_FLOOR_COST = 1.0
CARPET_COST = 2.0

_REFERENCE = re.compile(r"^([A-Z]+)([1-9][0-9]*)$")


def parse_reference(reference: str) -> Position:
    """Convert a grid reference such as ``"B3"`` into ``(row, column)``."""
    match = _REFERENCE.match(reference.strip().upper())
    if not match:
        raise ConfigurationError(f"invalid grid reference: {reference!r}")
    letters, number = match.groups()
    col = 0
    for letter in letters:
        col = col * 26 + (ord(letter) - ord("A") + 1)
    return int(number) - 1, col - 1


@dataclass(frozen=True)
class GridLayout:
    """A building floor plan. Every non-obstacle cell is one room.

    ``walls`` closes the connection between two adjacent rooms (think of a
    missing door), ``carpets`` are rooms that cost more energy to move into.
    """

    rows: int
    cols: int
    obstacles: frozenset[Position] = frozenset()
    walls: frozenset[frozenset[Position]] = frozenset()
    carpets: frozenset[Position] = frozenset()
    names: tuple[tuple[Position, str], ...] = ()

    def __post_init__(self) -> None:
        if not (1 <= self.rows <= MAX_SIDE and 1 <= self.cols <= MAX_SIDE):
            raise ConfigurationError(f"grid must be between 1x1 and {MAX_SIDE}x{MAX_SIDE}")
        for cell in self.obstacles | self.carpets:
            if not self.in_bounds(cell):
                raise ConfigurationError(f"cell {cell} is outside the {self.rows}x{self.cols} grid")
        for wall in self.walls:
            cells = sorted(wall)
            if len(cells) != 2 or not all(self.in_bounds(c) for c in cells):
                raise ConfigurationError(f"a wall must join two cells inside the grid: {cells}")
            (r1, c1), (r2, c2) = cells
            if abs(r1 - r2) + abs(c1 - c2) != 1:
                raise ConfigurationError(f"a wall must separate adjacent cells: {cells}")

    # -- queries -----------------------------------------------------------------
    def in_bounds(self, cell: Position) -> bool:
        return 0 <= cell[0] < self.rows and 0 <= cell[1] < self.cols

    def is_free(self, cell: Position) -> bool:
        return self.in_bounds(cell) and cell not in self.obstacles

    @cached_property
    def free_cells(self) -> tuple[Position, ...]:
        return tuple(
            (r, c) for r in range(self.rows) for c in range(self.cols) if (r, c) not in self.obstacles
        )

    def label(self, cell: Position) -> str:
        return dict(self.names).get(cell, default_label(cell))

    def position_of(self, label: str) -> Position:
        for cell, name in self.names:
            if name == label:
                return cell
        return parse_reference(label)

    def move_cost(self, cell: Position) -> float:
        """Energy needed to move *into* ``cell``."""
        return CARPET_COST if cell in self.carpets else HARD_FLOOR_COST

    def can_move(self, cell: Position, action: Action) -> bool:
        target = action.apply(cell)
        return self.is_free(target) and frozenset((cell, target)) not in self.walls

    def open_moves(self, cell: Position) -> tuple[Action, ...]:
        return tuple(a for a in MOVES if self.can_move(cell, a))

    def neighbors(self, cell: Position) -> list[tuple[Action, Position]]:
        return [(a, a.apply(cell)) for a in self.open_moves(cell)]

    def reachable_from(self, start: Position) -> frozenset[Position]:
        """All rooms connected to ``start`` (breadth-first flood fill)."""
        if not self.is_free(start):
            return frozenset()
        seen = {start}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for _, nxt in self.neighbors(cell):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return frozenset(seen)

    # -- edits (return new layouts) ---------------------------------------------
    def with_obstacle(self, cell: Position, present: bool = True) -> GridLayout:
        if not self.in_bounds(cell):
            raise ConfigurationError(f"cell {cell} is outside the grid")
        obstacles = self.obstacles | {cell} if present else self.obstacles - {cell}
        return replace(self, obstacles=frozenset(obstacles))

    # -- serialisation -------------------------------------------------------------
    def to_dict(self) -> dict:
        ref = default_label
        return {
            "rows": self.rows,
            "cols": self.cols,
            "obstacles": sorted(ref(c) for c in self.obstacles),
            "walls": sorted(sorted(ref(c) for c in wall) for wall in self.walls),
            "carpets": sorted(ref(c) for c in self.carpets),
            "names": {ref(c): name for c, name in self.names},
        }

    @classmethod
    def from_dict(cls, data: dict) -> GridLayout:
        try:
            return cls(
                rows=int(data["rows"]),
                cols=int(data["cols"]),
                obstacles=frozenset(parse_reference(r) for r in data.get("obstacles", [])),
                walls=frozenset(
                    frozenset(parse_reference(r) for r in pair) for pair in data.get("walls", [])
                ),
                carpets=frozenset(parse_reference(r) for r in data.get("carpets", [])),
                names=tuple(
                    sorted((parse_reference(k), str(v)) for k, v in data.get("names", {}).items())
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            if isinstance(error, ConfigurationError):
                raise
            raise ConfigurationError(f"invalid layout data: {error}") from error
