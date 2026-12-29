"""Decision records (explainability) and action feedback."""

from __future__ import annotations

from dataclasses import dataclass, field

from aial.core.actions import Action, Position


@dataclass
class Candidate:
    """An alternative the agent evaluated before choosing."""

    label: str
    action: Action
    score: float | None = None
    detail: str = ""
    selected: bool = False


@dataclass
class Decision:
    """A chosen action together with the reasoning that produced it.

    Every field is filled in by the agent from the same variables it used to pick
    the action, so the explainability panel shows the actual decision process.
    """

    action: Action
    rule: str
    observation: str
    knowledge: str
    objective: str
    available_actions: tuple[Action, ...]
    reason: str
    next_consideration: str
    candidates: list[Candidate] = field(default_factory=list)
    plan: tuple[Position, ...] = ()


@dataclass(frozen=True)
class ActionResult:
    """Feedback from the environment after an action is executed."""

    action: Action
    success: bool
    position_before: Position
    position_after: Position
    dirt_removed: int
    energy: float
    message: str
    bumped: bool = False
    spawned_dirt: Position | None = None
