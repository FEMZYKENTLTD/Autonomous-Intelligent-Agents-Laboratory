"""State representations for the learning agent.

The choice of state decides what Q-learning can and cannot learn:

* :class:`ExactLayoutEncoder` - (room, set of rooms confirmed clean, is the
  current room dirty). With independent random dirt this is a sufficient
  statistic, so the optimal policy for that building is representable. The
  table grows as 2^rooms, so it is limited to small buildings and does not
  transfer to other layouts.
* :class:`LocalFeatureEncoder` - (current room dirty, the four neighbouring
  exits, direction of the nearest room still needing attention according to the
  agent's own map). It is tiny and transfers to unseen layouts, but part of the
  problem-solving lives in the hand-designed "guidance" feature.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING

from aial.core.actions import MOVES, Action, Position, default_label, direction_between
from aial.core.exceptions import ConfigurationError
from aial.core.percept import Percept
from aial.environments.grid import GridLayout

if TYPE_CHECKING:  # annotation only; a runtime import would create a cycle with aial.agents
    from aial.agents.model import WorldModel

VACUUM_ACTIONS: tuple[Action, ...] = (*MOVES, Action.SUCK)
MAX_EXACT_ROOMS = 12


class StateEncoder(ABC):
    key: str = "encoder"
    title: str = "State encoder"

    @abstractmethod
    def encode(self, percept: Percept, model: WorldModel) -> Hashable:
        """Map the agent's current percept and model to a table key."""

    @abstractmethod
    def describe(self, state: Hashable) -> str:
        """Human-readable meaning of a state key."""

    @abstractmethod
    def columns(self, state: Hashable) -> dict[str, str]:
        """The same meaning split into short fields, for tables."""


class ExactLayoutEncoder(StateEncoder):
    key = "exact"
    title = "Exact layout state"

    def __init__(
        self,
        layout: GridLayout,
        start: Position,
        labeler: Callable[[Position], str] | None = None,
    ) -> None:
        self.rooms = sorted(layout.reachable_from(start))
        if len(self.rooms) > MAX_EXACT_ROOMS:
            raise ConfigurationError(
                f"the exact state representation supports at most {MAX_EXACT_ROOMS} rooms "
                f"(this building has {len(self.rooms)}); use the local-feature representation"
            )
        self._index = {room: i for i, room in enumerate(self.rooms)}
        self.label = labeler or layout.label

    def encode(self, percept: Percept, model: WorldModel) -> tuple[int, int, int]:
        mask = 0
        for i, room in enumerate(self.rooms):
            if model.confirmed_clean(room):
                mask |= 1 << i
        return (self._index.get(percept.position, -1), mask, int(percept.dirty))

    def describe(self, state: Hashable) -> str:
        position, mask, dirty = state
        room = "outside the trained rooms" if position < 0 else self.label(self.rooms[position])
        clean = [self.label(r) for i, r in enumerate(self.rooms) if mask >> i & 1]
        return (
            f"in {room}; {len(clean)}/{len(self.rooms)} rooms confirmed clean "
            f"({', '.join(clean) or 'none'}); current room {'dirty' if dirty else 'clean'}"
        )

    def columns(self, state: Hashable) -> dict[str, str]:
        position, mask, dirty = state
        clean = [self.label(r) for i, r in enumerate(self.rooms) if mask >> i & 1]
        return {
            "Room": "outside" if position < 0 else self.label(self.rooms[position]),
            "Room is": "dirty" if dirty else "clean",
            "Confirmed clean": f"{len(clean)}/{len(self.rooms)}: {' '.join(clean) or '-'}",
        }


class LocalFeatureEncoder(StateEncoder):
    key = "local"
    title = "Local-feature state (transferable)"

    def __init__(self, labeler: Callable[[Position], str] = default_label) -> None:
        self.label = labeler

    def encode(self, percept: Percept, model: WorldModel) -> tuple[int, str, str]:
        here = percept.position
        exits = dict((move, cell) for move, cell in model.neighbors(here))
        neighbours = "".join(
            "W" if move not in exits else ("P" if model.needs_attention(exits[move]) else "C")
            for move in MOVES
        )
        route = model.path(here, lambda p: p != here and model.needs_attention(p))
        guidance = direction_between(here, route[0]).value if route else "-"
        return (int(percept.dirty), neighbours, guidance)

    def describe(self, state: Hashable) -> str:
        dirty, neighbours, guidance = state
        words = {"W": "wall", "C": "checked", "P": "pending"}
        around = ", ".join(f"{move.value} {words[flag]}" for move, flag in zip(MOVES, neighbours))
        heading = "none" if guidance == "-" else guidance
        return (
            f"current room {'dirty' if dirty else 'clean'}; neighbours: {around}; "
            f"nearest pending room lies {heading}"
        )

    def columns(self, state: Hashable) -> dict[str, str]:
        dirty, neighbours, guidance = state
        symbols = {"W": "#", "C": "\u2713", "P": "\u25cf"}
        return {
            "Room": "dirty" if dirty else "clean",
            "Neighbours \u2191\u2192\u2193\u2190": " ".join(symbols[flag] for flag in neighbours),
            "Pending lies": "-" if guidance == "-" else guidance,
        }
