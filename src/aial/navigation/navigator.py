"""An agent that searches for a destination, moves there and replans.

The agent holds a map of the environment (its *beliefs*). Some connections may
be blocked without the agent knowing; its sensors reveal the status of the
connections leaving its current location. When the plan turns out to be wrong,
it updates the map and searches again - perception, decision and action for
Practical Exercise 2.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from aial.algorithms.heuristics import make_heuristic
from aial.algorithms.result import SearchResult
from aial.algorithms.search import ALGORITHM_TITLES, run_search
from aial.environments.graph import LocationGraph
from aial.navigation.comparison import default_heuristic


@dataclass(frozen=True)
class NavigationStep:
    """One perceive-decide-act cycle, with the eight explanation fields."""

    index: int
    location: str
    observation: str
    knowledge: str
    objective: str
    available: tuple[str, ...]
    selected: str
    reason: str
    outcome: str
    next_consideration: str
    plan: tuple[str, ...]
    replanned: bool
    cost_so_far: float


class DestinationSearchAgent:
    def __init__(
        self,
        graph: LocationGraph,
        start: str,
        goal: str,
        algorithm: str = "astar",
        heuristic: str | None = None,
        hidden_blocks: Iterable[tuple[str, str]] = (),
    ) -> None:
        self.map = graph.copy()
        self.truth = graph.copy()
        for u, v in hidden_blocks:
            self.truth.block_edge(u, v)
        self.start, self.goal = start, goal
        self.algorithm = algorithm
        self.heuristic_name = heuristic or default_heuristic(graph, goal)
        make_heuristic(self.heuristic_name, graph, goal)  # validates names early
        run_search("ucs", graph, start, goal, record_trace=False)  # validates locations
        self.reset()

    def reset(self) -> None:
        self.belief = self.map.copy()
        self.location = self.start
        self.route = [self.start]
        self.cost = 0.0
        self.plan: list[str] = []
        self.steps: list[NavigationStep] = []
        self.searches: list[SearchResult] = []
        self.status: str | None = None  # "arrived", "unreachable" or None while running

    @property
    def finished(self) -> bool:
        return self.status is not None

    def _sense(self) -> tuple[list[str], list[str]]:
        """Return (open neighbours, newly discovered blocked neighbours)."""
        here = self.location
        newly_blocked = []
        for neighbor, _ in self.belief.neighbors(here):
            if self.truth.is_blocked(here, neighbor):
                self.belief.block_edge(here, neighbor)
                newly_blocked.append(neighbor)
        return [n for n, _ in self.belief.neighbors(here)], newly_blocked

    def _search(self) -> SearchResult:
        heuristic = make_heuristic(self.heuristic_name, self.belief, self.goal)
        result = run_search(
            self.algorithm, self.belief, self.location, self.goal, heuristic, record_trace=True
        )
        self.searches.append(result)
        return result

    def step(self) -> NavigationStep | None:
        if self.finished:
            return None
        here = self.location
        open_neighbors, newly_blocked = self._sense()
        route_so_far = " → ".join(self.route)
        known_blocks = len(self.belief.blocked_edges)

        observation = f"At {here}. Open connections lead to: {', '.join(open_neighbors) or 'none'}."
        if newly_blocked:
            observation += f" Found the way to {', '.join(newly_blocked)} blocked."

        replanned = False
        plan_broken = bool(self.plan) and (
            self.plan[0] != here or (len(self.plan) > 1 and self.plan[1] not in open_neighbors)
        )
        if here == self.goal:
            self.status = "arrived"
            selected, plan = "STOP", ()
            reason = "Goal test: the current location is the destination."
            outcome = (
                f"Arrived after {len(self.route) - 1} moves with total cost {self.cost:g} "
                f"{self.belief.units}."
            )
            following = "Nothing: the destination has been reached."
        else:
            if not self.plan or plan_broken:
                replanned = bool(self.searches)
                result = self._search()
                self.plan = result.path
            if not self.plan or len(self.plan) < 2:
                self.status = "unreachable"
                selected, plan = "STOP", ()
                reason = (
                    f"{ALGORITHM_TITLES[self.algorithm]} on the current map finds no route to "
                    f"{self.goal}."
                )
                outcome = f"The destination is unreachable from {here}."
                following = "Nothing unless a connection re-opens."
            else:
                nxt = self.plan[1]
                selected = f"Move to {nxt}"
                plan = tuple(self.plan)
                latest = self.searches[-1]
                verb = "Replanned with" if replanned else "Planned with"
                if plan_broken or replanned or len(self.route) == 1:
                    reason = (
                        f"{verb} {ALGORITHM_TITLES[self.algorithm]} "
                        f"({latest.nodes_expanded} nodes expanded): {' → '.join(self.plan)}."
                    )
                else:
                    reason = f"Following the current plan: {' → '.join(self.plan)}."
                step_cost = self.belief.edge_cost(here, nxt)
                self.cost += step_cost
                self.location = nxt
                self.route.append(nxt)
                self.plan = self.plan[1:]
                outcome = f"Moved to {nxt} (+{step_cost:g}, total {self.cost:g})."
                following = (
                    f"Sense the connections at {nxt}; continue the plan or replan if it is broken."
                )
        record = NavigationStep(
            index=len(self.steps) + 1,
            location=here,
            observation=observation,
            knowledge=(
                f"Map of {len(self.belief)} locations; {known_blocks} blocked connection(s) "
                f"known. Route so far: {route_so_far}."
            ),
            objective=f"Reach {self.goal} from {self.start}.",
            available=tuple(f"Move to {n}" for n in open_neighbors) + ("STOP",),
            selected=selected,
            reason=reason,
            outcome=outcome,
            next_consideration=following,
            plan=plan,
            replanned=replanned,
            cost_so_far=self.cost,
        )
        self.steps.append(record)
        return record

    def run(self, max_steps: int = 1000) -> DestinationSearchAgent:
        while not self.finished and len(self.steps) < max_steps:
            self.step()
        return self
