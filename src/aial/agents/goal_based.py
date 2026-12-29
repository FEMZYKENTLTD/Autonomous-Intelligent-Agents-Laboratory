"""Agent 3: the goal-based agent.

It has an explicit goal (every accessible room clean), tests whether the goal is
met, and *plans ahead*: a breadth-first search over its internal model finds the
shortest route to the nearest room that still violates the goal. The plan is
followed step by step and recomputed when it becomes invalid (for example when
an obstacle appears or the sensors show the target is already clean).
"""

from __future__ import annotations

from collections.abc import Callable

from aial.agents.describe import describe_percept
from aial.agents.model import WorldModel
from aial.core.actions import Action, Position, default_label, direction_between
from aial.core.agent import Agent, Goal
from aial.core.decision import Candidate, Decision
from aial.core.percept import Percept

CLEAN_ALL_GOAL = Goal(
    description="Every accessible room is explored and clean.",
    is_satisfied=lambda model: not model.reachable_attention(),
)


class GoalBasedAgent(Agent):
    kind = "goal_based"
    name = "Goal-Based Agent"

    def __init__(
        self, labeler: Callable[[Position], str] = default_label, goal: Goal = CLEAN_ALL_GOAL
    ) -> None:
        super().__init__(labeler)
        self.goal = goal
        self.objective = f"Goal: {goal.description}"
        self.reset()

    def reset(self) -> None:
        self._model = WorldModel()
        self._plan: list[Position] = []
        self._target: Position | None = None
        self.replans = 0
        self.last_replan_reason = ""

    @property
    def model(self) -> WorldModel:
        return self._model

    @property
    def plan(self) -> list[Position]:
        return list(self._plan)

    def perceive(self, percept: Percept) -> None:
        self._model.update(percept, self.label)

    def _plan_problem(self, here: Position) -> str | None:
        if not self._plan:
            return "there is no active plan"
        assert self._target is not None
        if not self._model.needs_attention(self._target):
            return f"target {self.label(self._target)} no longer needs attention"
        if self._plan[0] not in [cell for _, cell in self._model.neighbors(here)]:
            return "the next planned step is blocked"
        return None

    def decide(self, percept: Percept) -> Decision:
        model = self._model
        here = percept.position
        if self._plan and self._plan[0] == here:
            self._plan.pop(0)

        pending = model.reachable_attention()
        note = ""
        if percept.dirty:
            action = Action.SUCK
            self._plan, self._target = [], here
            rule = "Current room violates the goal: Suck"
            reason = "This room is dirty, so cleaning it is the first step towards the goal."
        elif self.goal.is_satisfied(model):
            action = Action.STOP
            self._plan, self._target = [], None
            unreachable = model.unreachable_attention()
            rule = "Goal satisfied: Stop"
            reason = "The goal test succeeds: no reachable room is dirty or unexplored."
            if unreachable:
                reason += (
                    " Some discovered rooms cannot be reached: "
                    + ", ".join(self.label(p) for p in unreachable)
                    + "."
                )
        else:
            problem = self._plan_problem(here)
            if problem:
                route = model.path(here, lambda p: p != here and model.needs_attention(p))
                self._plan = route or []
                self._target = self._plan[-1] if self._plan else None
                self.replans += 1
                self.last_replan_reason = problem
                note = f"Replanned because {problem}. "
            next_cell = self._plan[0]
            action = direction_between(here, next_cell)
            rule = "Follow the plan towards the nearest goal-violating room"
            steps = " → ".join(self.label(p) for p in (here, *self._plan))
            reason = (
                f"{note}Breadth-first search over the model gives the shortest route to "
                f"{self.label(self._target)}: {steps}. Take the first step."
            )

        distances = model.distances(here)
        nearest = sorted(pending, key=lambda p: (distances[p], p))[:6]
        candidates = [
            Candidate(
                label=f"Head to {self.label(p)} "
                f"({model.status(p) if model.explored(p) else 'unexplored'})",
                action=action,
                detail=f"{distances[p]} move{'' if distances[p] == 1 else 's'} away",
                selected=p == self._target,
            )
            for p in nearest
        ]
        knowledge = (
            f"{len(model.cells)} rooms discovered. Goal test: {len(pending)} reachable room(s) "
            "still dirty or unexplored."
        )
        if action is Action.STOP:
            next_consideration = "Nothing: the goal has been reached."
        elif action is Action.SUCK:
            next_consideration = "Test the goal again, then plan a route to the next room."
        else:
            upcoming = self._plan[1:]
            next_consideration = (
                "Continue the plan to "
                + " → ".join(self.label(p) for p in upcoming)
                + ", checking each step stays valid."
                if upcoming
                else f"Check {self.label(self._target)} on arrival."
            )
        return Decision(
            action=action,
            rule=rule,
            observation=describe_percept(percept, self.label),
            knowledge=knowledge,
            objective=self.objective,
            available_actions=(*percept.open_moves, Action.SUCK, Action.STOP),
            reason=reason,
            next_consideration=next_consideration,
            candidates=candidates,
            plan=(here, *self._plan) if self._plan else (),
        )

    def internal_state(self) -> dict:
        state = self._model.summary(self.label)
        state.update(
            goal=self.goal.description,
            target=None if self._target is None else self.label(self._target),
            plan=[self.label(p) for p in self._plan],
            replans=self.replans,
            last_replan_reason=self.last_replan_reason,
        )
        return state
