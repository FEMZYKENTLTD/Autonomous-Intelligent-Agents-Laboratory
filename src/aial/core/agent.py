"""The common agent interface shared by all five architectures.

The simulation loop is the classic perceive-decide-act cycle::

    percept  = environment.sense()          # perception
    decision = agent.act(percept)           # state update + decision making
    result   = environment.execute(...)     # action execution
    agent.feedback(result)                  # feedback (and, if supported, learning)

``act`` is a template method: :meth:`perceive` updates internal state (a no-op for
a simple reflex agent) and :meth:`decide` selects the action.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from aial.core.actions import Position, default_label
from aial.core.decision import ActionResult, Decision
from aial.core.percept import Percept

if TYPE_CHECKING:  # pragma: no cover
    from aial.agents.model import WorldModel


@dataclass(frozen=True)
class Goal:
    """An explicit goal with a test the agent can evaluate on its own knowledge."""

    description: str
    is_satisfied: Callable[[WorldModel], bool]


class Agent(ABC):
    """Base class of every AIAL agent."""

    kind: ClassVar[str] = "agent"
    name: ClassVar[str] = "Agent"
    objective: str = "Keep the environment clean."

    def __init__(self, labeler: Callable[[Position], str] = default_label) -> None:
        self.label = labeler

    def reset(self) -> None:
        """Forget everything about the current episode (learned knowledge is kept)."""

    def perceive(self, percept: Percept) -> None:
        """Update internal state from a percept. Reflex agents keep no state."""

    @abstractmethod
    def decide(self, percept: Percept) -> Decision:
        """Choose an action for ``percept``."""

    def act(self, percept: Percept) -> Decision:
        self.perceive(percept)
        return self.decide(percept)

    def feedback(self, result: ActionResult) -> None:
        """Receive the outcome of the last action."""

    @property
    def model(self) -> WorldModel | None:
        """The agent's internal model, if its architecture has one."""
        return None

    def internal_state(self) -> dict[str, Any]:
        """A JSON-friendly description of internal state for inspection."""
        return {}
