"""Turn percepts into the plain-language observations shown to users."""

from __future__ import annotations

from collections.abc import Callable

from aial.core.actions import Position
from aial.core.percept import Percept


def describe_percept(percept: Percept, label: Callable[[Position], str]) -> str:
    text = f"Room {label(percept.position)} is {percept.status}"
    if percept.dirt_level > 1:
        text += f" (dirt level {percept.dirt_level})"
    exits = ", ".join(move.value for move in percept.open_moves) or "none"
    text += f"; open exits: {exits}"
    others = [p for p in percept.cells if p != percept.position]
    if others:
        dirty = sorted(label(p) for p in others if percept.cells[p].dirt_level > 0)
        if len(dirty) > 6:
            text += f"; sensors report {len(dirty)} other dirty rooms"
        elif dirty:
            text += f"; sensors also report dirt in {', '.join(dirty)}"
        else:
            text += "; no dirt in the other sensed rooms"
    if percept.bumped:
        text += "; the last move bumped into an obstacle"
    return text + "."
