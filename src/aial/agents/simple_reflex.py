"""Agent 1: the simple reflex agent.

Its action depends only on the *current* percept through condition-action rules.
It stores no percept history and builds no model, so it cannot know which rooms
it has already cleaned or when the whole job is done.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from aial.agents.describe import describe_percept
from aial.core.actions import Action, Position, default_label
from aial.core.agent import Agent
from aial.core.decision import Candidate, Decision
from aial.core.percept import Percept

FIXED_ORDER: tuple[Action, ...] = (Action.RIGHT, Action.DOWN, Action.LEFT, Action.UP)

RULES: tuple[tuple[str, str], ...] = (
    ("IF status = Dirty", "THEN Suck"),
    ("IF status = Clean AND an exit is open", "THEN Move through an open exit"),
    ("IF status = Clean AND no exit is open", "THEN Stop"),
)


class SimpleReflexAgent(Agent):
    """Condition-action rules over the current percept only.

    ``policy="random"`` chooses a random open exit (randomisation lets a reflex
    agent escape infinite loops); ``policy="fixed"`` always takes the first open
    exit in the order RIGHT, DOWN, LEFT, UP, which can loop forever.
    """

    kind = "simple_reflex"
    name = "Simple Reflex Agent"

    def __init__(
        self,
        policy: str = "random",
        seed: int = 0,
        labeler: Callable[[Position], str] = default_label,
    ) -> None:
        super().__init__(labeler)
        if policy not in ("random", "fixed"):
            raise ValueError("policy must be 'random' or 'fixed'")
        self.policy = policy
        self.seed = seed
        self.objective = "React to the current percept using condition-action rules (no goal)."
        self.reset()

    def reset(self) -> None:
        # The random generator is part of the action-selection mechanism, not a
        # model of the world: it stores nothing about what was perceived.
        self._rng = random.Random(f"reflex:{self.seed}")

    def decide(self, percept: Percept) -> Decision:
        moves = percept.open_moves
        available = (*moves, Action.SUCK, Action.STOP)
        if percept.dirty:
            action = Action.SUCK
            rule = "IF status = Dirty THEN Suck"
            reason = "The dirt sensor reports the current room as dirty, so rule 1 fires."
        elif moves:
            if self.policy == "random":
                action = self._rng.choice(list(moves))
                rule = "IF status = Clean THEN Move (random open exit)"
                reason = (
                    f"The room is clean, so rule 2 fires: pick one of {len(moves)} open exits "
                    f"at random ({action.value})."
                )
            else:
                action = next(move for move in FIXED_ORDER if move in moves)
                rule = "IF status = Clean THEN Move (first open of RIGHT, DOWN, LEFT, UP)"
                reason = (
                    f"The room is clean, so rule 2 fires: {action.value} is the first open exit "
                    "in the fixed priority order."
                )
        else:
            action = Action.STOP
            rule = "IF status = Clean AND no exit THEN Stop"
            reason = "The room is clean and every exit is blocked, so rule 3 fires."

        candidates = [
            Candidate(
                label=f"{condition} {effect}",
                action=action,
                selected=(index == 0 and percept.dirty)
                or (index == 1 and not percept.dirty and bool(moves))
                or (index == 2 and not percept.dirty and not moves),
            )
            for index, (condition, effect) in enumerate(RULES)
        ]
        return Decision(
            action=action,
            rule=rule,
            observation=describe_percept(percept, self.label),
            knowledge="Only the current percept. No memory of earlier rooms is kept.",
            objective=self.objective,
            available_actions=available,
            reason=reason,
            next_consideration="The next percept alone. It has no plan and no history.",
            candidates=candidates,
        )

    def internal_state(self) -> dict:
        return {"memory": "none", "policy": self.policy}
