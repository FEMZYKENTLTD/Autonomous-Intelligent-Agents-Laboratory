"""Percepts: the only information an agent receives from its environment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from aial.core.actions import Action, Position


@dataclass(frozen=True)
class CellObservation:
    """What the sensors report about one room.

    ``open_moves`` and ``floor_cost`` are ``None`` when the sensor cannot measure
    them (for example the dirt camera of an adjacent room).
    """

    dirt_level: int
    open_moves: tuple[Action, ...] | None = None
    floor_cost: float | None = None


@dataclass(frozen=True)
class Percept:
    """A single observation of the vacuum world.

    ``cells`` always contains the agent's current room. With richer sensors it
    also contains neighbouring rooms ("adjacent" mode) or every room ("full"
    mode), which lets AIAL contrast partial and full observability.
    """

    step: int
    position: Position
    cells: Mapping[Position, CellObservation]
    bumped: bool = False
    energy_used: float = 0.0
    battery_remaining: float | None = None

    @property
    def current(self) -> CellObservation:
        return self.cells[self.position]

    @property
    def dirt_level(self) -> int:
        return self.current.dirt_level

    @property
    def dirty(self) -> bool:
        return self.current.dirt_level > 0

    @property
    def status(self) -> str:
        return "Dirty" if self.dirty else "Clean"

    @property
    def open_moves(self) -> tuple[Action, ...]:
        return self.current.open_moves or ()
