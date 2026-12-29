"""Actions available to vacuum-world agents and basic grid geometry."""

from __future__ import annotations

from enum import StrEnum

Position = tuple[int, int]
"""A grid cell as ``(row, column)``, both zero-based."""


class Action(StrEnum):
    """The agent's actuator commands.

    ``STOP`` means the agent halts because it has nothing (worthwhile) left to do.
    """

    UP = "UP"
    RIGHT = "RIGHT"
    DOWN = "DOWN"
    LEFT = "LEFT"
    SUCK = "SUCK"
    STOP = "STOP"

    @property
    def is_move(self) -> bool:
        return self in _DELTAS

    def apply(self, position: Position) -> Position:
        """Return the cell reached by moving from ``position`` (moves only)."""
        d_row, d_col = _DELTAS[self]
        return position[0] + d_row, position[1] + d_col

    @property
    def opposite(self) -> Action:
        return _OPPOSITE[self]


_DELTAS: dict[Action, tuple[int, int]] = {
    Action.UP: (-1, 0),
    Action.RIGHT: (0, 1),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
}
_OPPOSITE = {
    Action.UP: Action.DOWN,
    Action.DOWN: Action.UP,
    Action.LEFT: Action.RIGHT,
    Action.RIGHT: Action.LEFT,
}

MOVES: tuple[Action, ...] = (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT)
"""Movement actions in the fixed (clockwise) order used for tie-breaking."""


def direction_between(source: Position, target: Position) -> Action:
    """Return the move that takes an agent from ``source`` to adjacent ``target``."""
    for action in MOVES:
        if action.apply(source) == target:
            return action
    raise ValueError(f"cells {source} and {target} are not adjacent")


def default_label(position: Position) -> str:
    """Spreadsheet-style room name: column letter followed by row number (A1, B1, ...)."""
    row, col = position
    letters = ""
    col += 1
    while col:
        col, remainder = divmod(col - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return f"{letters}{row + 1}"
