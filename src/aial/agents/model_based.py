"""Agent 2: the model-based reflex agent.

It maintains an internal model (discovered rooms, exits, observed status, visit
counts, movement history) and fires condition-action rules on the *current
percept plus that state*. It does not search for routes to future goals: when no
neighbouring room needs attention it simply retraces its steps (backtracking),
which yields a depth-first sweep of a partially observed building.
"""

from __future__ import annotations

from collections.abc import Callable

from aial.agents.describe import describe_percept
from aial.agents.model import WorldModel
from aial.core.actions import Action, Position, default_label, direction_between
from aial.core.agent import Agent
from aial.core.decision import Candidate, Decision
from aial.core.percept import Percept

RULES: tuple[str, ...] = (
    "R1: IF current room is dirty THEN Suck",
    "R2: IF a neighbouring room is known dirty THEN move there",
    "R3: IF a neighbouring room is unexplored THEN explore it",
    "R4: IF no neighbour needs attention THEN backtrack along the movement history",
    "R5: IF rooms still need checking but the history is exhausted THEN go to the "
    "least-visited neighbour",
    "R6: IF no discovered room needs attention THEN Stop",
)


class ModelBasedReflexAgent(Agent):
    kind = "model_based"
    name = "Model-Based Reflex Agent"

    def __init__(self, labeler: Callable[[Position], str] = default_label) -> None:
        super().__init__(labeler)
        self.objective = "Keep every discovered room checked and clean, using remembered state."
        self.reset()

    def reset(self) -> None:
        self._model = WorldModel()
        self._trail: list[Position] = []  # backtracking stack
        self._steps_back = 0

    @property
    def model(self) -> WorldModel:
        return self._model

    def perceive(self, percept: Percept) -> None:
        self._model.update(percept, self.label)

    def decide(self, percept: Percept) -> Decision:
        model = self._model
        here = percept.position
        neighbours = model.neighbors(here)
        dirty_near = [(a, c) for a, c in neighbours if (model.dirt(c) or 0) > 0]
        unexplored_near = [(a, c) for a, c in neighbours if not model.explored(c)]
        pending = model.reachable_attention()

        if percept.dirty:
            action, fired = Action.SUCK, 0
            reason = "R1: the current room is dirty."
        elif not pending:
            action, fired = Action.STOP, 5
            reason = "R6: the model holds no reachable room that is dirty or unexplored."
        elif dirty_near:
            action, target = dirty_near[0]
            self._trail.append(here)
            fired = 1
            reason = f"R2: the model says neighbouring room {self.label(target)} is dirty."
        elif unexplored_near:
            action, target = unexplored_near[0]
            self._trail.append(here)
            fired = 2
            reason = f"R3: neighbouring room {self.label(target)} has not been explored yet."
        else:
            action, fired, reason = self._retrace(here, neighbours)

        available = (*percept.open_moves, Action.SUCK, Action.STOP)
        candidates = [
            Candidate(label=rule, action=action, selected=index == fired)
            for index, rule in enumerate(RULES)
        ]
        visited = sum(1 for p in model.cells if model.visited(p))
        knowledge = (
            f"{len(model.cells)} rooms discovered, {visited} visited, "
            f"{len(model.known_dirty())} known dirty, "
            f"{sum(1 for p in model.cells if not model.explored(p))} unexplored. "
            f"Backtrack trail length: {len(self._trail)}."
        )
        if model.changes:
            knowledge += " Latest model changes: " + "; ".join(model.changes[:4]) + "."
        if action is Action.STOP:
            next_consideration = "Nothing further unless the environment changes."
        elif action is Action.SUCK:
            next_consideration = "Re-check this room, then look for unchecked or dirty neighbours."
        else:
            next_consideration = (
                f"Sense {self.label(action.apply(here))} and update the model before choosing "
                "again."
            )
        return Decision(
            action=action,
            rule=RULES[fired],
            observation=describe_percept(percept, self.label),
            knowledge=knowledge,
            objective=self.objective,
            available_actions=available,
            reason=reason,
            next_consideration=next_consideration,
            candidates=candidates,
        )

    def _retrace(
        self, here: Position, neighbours: list[tuple[Action, Position]]
    ) -> tuple[Action, int, str]:
        open_cells = {cell: move for move, cell in neighbours}
        while self._trail:
            previous = self._trail.pop()
            if previous in open_cells:
                return (
                    direction_between(here, previous),
                    3,
                    f"R4: no neighbour needs attention, so retrace to {self.label(previous)}.",
                )
        if neighbours:
            move, cell = min(
                neighbours, key=lambda item: (self._model.cells[item[1]].visits, item[1])
            )
            return (
                move,
                4,
                f"R5: the trail is exhausted; {self.label(cell)} is the least-visited neighbour.",
            )
        return Action.STOP, 5, "R6: there is no open exit."

    def internal_state(self) -> dict:
        state = self._model.summary(self.label)
        state["backtrack_trail"] = [self.label(p) for p in self._trail]
        return state
