"""Agent 4: the utility-based agent.

Instead of a binary goal it scores every option with an explicit utility
function and picks the highest. For a target room *r*:

    U(r) = w_clean * C - w_remaining * (X - C)
           - w_movement * M - w_energy * E - w_distance * D - w_time * T

========  ===================================================================
C         cleaning effectiveness: expected dirt units the visit leads to - the
          room's own dirt plus, for an unexplored room, the dirt expected in the
          rooms it is likely to reveal (the value of information)
X         expected dirt units in all reachable pending rooms
M         movement cost: floor-weighted cost of the cheapest known route
D         distance: number of moves on that route
E         energy consumed: M + (own dirt) x SUCK energy (battery units)
T         time: D + own dirt, in steps
========  ===================================================================

Stopping is also an option, scored by the *remaining dirt* it would leave behind:

    U(stop) = - w_remaining * X

Both options are judged by the dirt they would leave behind, so a target is worth
visiting exactly when (w_clean + w_remaining) * C exceeds its costs.

Beliefs adapt to the building: the dirt probability of an unseen room is
estimated from the rooms observed so far (Laplace's rule of succession) and the
number of rooms an unexplored room reveals from the agent's own exploration so
far (rooms discovered per room explored). The agent looks one target ahead; it
does not optimise complete tours.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

from aial.agents.describe import describe_percept
from aial.agents.model import WorldModel
from aial.core.actions import Action, Position, default_label, direction_between
from aial.core.agent import Agent
from aial.core.decision import Candidate, Decision
from aial.core.percept import Percept
from aial.environments.vacuum_world import SUCK_ENERGY


@dataclass(frozen=True)
class UtilityWeights:
    """Exchange rates between the quantities the agent cares about (utility points)."""

    cleaning: float = 10.0  # per expected dirt unit removed
    remaining: float = 20.0  # penalty per expected dirt unit left behind on stopping
    energy: float = 0.5  # per battery unit consumed
    movement: float = 0.5  # per unit of floor-dependent travel cost
    distance: float = 0.2  # per move
    time: float = 0.2  # per time step

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"utility weight {name!r} must be a non-negative number")

    def move_price(self, floor_cost: float = 1.0) -> float:
        """Utility lost by one move onto a floor with the given cost."""
        return (self.movement + self.energy) * floor_cost + self.distance + self.time

    def suck_price(self) -> float:
        """Utility lost by one SUCK action."""
        return self.energy * SUCK_ENERGY + self.time

    def worthwhile_detour(self) -> float:
        """Hard-floor moves that one certain unit of dirt justifies over stopping."""
        price = self.move_price()
        net = self.cleaning + self.remaining - self.suck_price()
        return math.inf if price == 0 else max(0.0, net / price)


WEIGHT_PROFILES: dict[str, UtilityWeights] = {
    "Balanced": UtilityWeights(),
    "Thorough": UtilityWeights(remaining=200.0, energy=0.2, movement=0.2, distance=0.1, time=0.1),
    "Energy saver": UtilityWeights(remaining=2.0, energy=1.5, movement=1.5),
}


@dataclass(frozen=True)
class Option:
    """One evaluated target room."""

    target: Position
    own_dirt: float
    revealed_dirt: float
    movement: float
    moves: int
    energy: float
    time: float
    utility: float
    feasible: bool = True

    @property
    def expected_dirt(self) -> float:
        return self.own_dirt + self.revealed_dirt


class UtilityBasedAgent(Agent):
    kind = "utility_based"
    name = "Utility-Based Agent"

    def __init__(
        self,
        weights: UtilityWeights | None = None,
        labeler: Callable[[Position], str] = default_label,
    ) -> None:
        super().__init__(labeler)
        self.weights = weights or UtilityWeights()
        self.objective = "Maximise expected utility: clean a lot while spending little."
        self.reset()

    def reset(self) -> None:
        self._model = WorldModel()
        self._target: Position | None = None
        self._first_seen: dict[Position, int] = {}

    @property
    def model(self) -> WorldModel:
        return self._model

    def perceive(self, percept: Percept) -> None:
        self._model.update(percept, self.label)
        for position, observation in percept.cells.items():
            self._first_seen.setdefault(position, observation.dirt_level)

    # -- beliefs -----------------------------------------------------------------------
    def dirt_prior(self) -> tuple[float, float]:
        """(probability a new room is dirty, mean dirt level of dirty rooms)."""
        levels = [level for level in self._first_seen.values() if level > 0]
        probability = (len(levels) + 1) / (len(self._first_seen) + 2)
        mean_level = sum(levels) / len(levels) if levels else 1.0
        return probability, mean_level

    def reveal_rate(self) -> float:
        """Average number of new rooms discovered per room explored so far."""
        explored = sum(1 for cell in self._model.cells.values() if cell.explored)
        return (len(self._model.cells) - 1) / max(1, explored)

    def expected_dirt(self, position: Position) -> tuple[float, float]:
        """(dirt expected in the room itself, dirt expected in rooms it reveals)."""
        probability, mean_level = self.dirt_prior()
        level = self._model.dirt(position)
        if level is None:
            own = probability * mean_level
        else:
            own = float(level)
        revealed = 0.0
        if not self._model.explored(position):
            revealed = self.reveal_rate() * probability * mean_level
        return own, revealed

    def evaluate(self, percept: Percept) -> tuple[list[Option], float, dict[Position, Position]]:
        """Score every reachable pending room; also return U(stop) and BFS parents."""
        w = self.weights
        model = self._model
        costs, moves, parents = model.cheapest_routes(percept.position)
        pending = model.reachable_attention()
        beliefs = {room: self.expected_dirt(room) for room in pending}
        expected_total = sum(own + revealed for own, revealed in beliefs.values())
        options = []
        for room, (own, revealed) in beliefs.items():
            movement, distance = costs[room], moves[room]
            energy = movement + own * SUCK_ENERGY
            duration = distance + own
            utility = (
                w.cleaning * (own + revealed)
                - w.remaining * (expected_total - own - revealed)
                - w.movement * movement
                - w.energy * energy
                - w.distance * distance
                - w.time * duration
            )
            feasible = True
            if percept.battery_remaining is not None:
                feasible = movement + (SUCK_ENERGY if model.dirt(room) else 0.0) <= (
                    percept.battery_remaining + 1e-9
                )
            options.append(
                Option(
                    room, own, revealed, movement, distance, energy, duration, utility, feasible
                )
            )
        return options, -w.remaining * expected_total + 0.0, parents  # + 0.0 avoids "-0.0"

    def decide(self, percept: Percept) -> Decision:
        here = percept.position
        w = self.weights
        options, stop_utility, parents = self.evaluate(percept)
        feasible = [o for o in options if o.feasible]
        feasible.sort(key=lambda o: (-o.utility, o.target != self._target, o.moves, o.target))
        best = feasible[0] if feasible else None

        plan: tuple[Position, ...] = ()
        current = next((o for o in feasible if o.target == here), None)
        if percept.dirty and current is not None:
            action = Action.SUCK
            chosen = here
            rule = "Clean the current room first (it dominates leaving and returning)"
            reason = (
                f"U(clean here) = {current.utility:+.2f} (stopping: {stop_utility:+.2f}). "
                "Going elsewhere and returning later "
                "would remove the same dirt with strictly more movement, so that option is "
                "discarded."
            )
        elif best is None or stop_utility >= best.utility:
            action = Action.STOP
            chosen = None
            rule = "Stop: no option has higher utility than stopping"
            if best is None:
                reason = "There is no reachable pending room left to evaluate."
            else:
                reason = (
                    f"U(stop) = {stop_utility:+.2f} is at least as high as the best target "
                    f"{self.label(best.target)} with U = {best.utility:+.2f}."
                )
        else:
            chosen = best.target
            total = sum(o.expected_dirt for o in options)
            left_behind = total - best.expected_dirt
            route = [best.target]
            while parents.get(route[-1], here) != here:
                route.append(parents[route[-1]])
            route.reverse()
            action = direction_between(here, route[0])
            plan = (here, *route)
            rule = "Move towards the highest-utility room"
            reason = (
                f"{self.label(best.target)} has the highest utility "
                f"U = {w.cleaning:g}×{best.expected_dirt:.2f}"
                f" − {w.remaining:g}×{left_behind:.2f} left − {w.movement:g}×{best.movement:g}"
                f" − {w.energy:g}×{best.energy:.2f} − {w.distance:g}×{best.moves}"
                f" − {w.time:g}×{best.time:.2f} = {best.utility:+.2f}"
                f" (stopping: {stop_utility:+.2f})."
            )
        self._target = chosen

        shown = sorted(options, key=lambda o: -o.utility)[:6]
        if chosen is not None and all(o.target != chosen for o in shown):
            shown.append(next(o for o in options if o.target == chosen))
        candidates = [
            Candidate(
                label=f"Go to and clean {self.label(o.target)}",
                action=action,
                score=round(o.utility, 2),
                detail=(
                    f"C={o.own_dirt:.2f}+{o.revealed_dirt:.2f} revealed M={o.movement:g} "
                    f"D={o.moves} E={o.energy:.2f} T={o.time:.2f}"
                    + ("" if o.feasible else " (not enough battery)")
                ),
                selected=o.target == chosen,
            )
            for o in shown
        ]
        candidates.append(
            Candidate(
                label="Stop",
                action=Action.STOP,
                score=round(stop_utility, 2),
                detail="penalty for dirt left behind",
                selected=action is Action.STOP,
            )
        )
        probability, mean_level = self.dirt_prior()
        knowledge = (
            f"{len(self._model.cells)} rooms discovered; {len(options)} pending. Estimated dirt "
            f"probability of an unseen room: {probability:.2f} (mean level {mean_level:.2f}); "
            f"an unexplored room reveals about {self.reveal_rate():.1f} more. "
            f"Energy used so far: {percept.energy_used:g}."
        )
        if action is Action.STOP:
            next_consideration = "Nothing further unless new information changes the utilities."
        elif action is Action.SUCK:
            next_consideration = "Re-score all pending rooms from this position."
        else:
            next_consideration = (
                f"After moving, re-score every option; continue to {self.label(chosen)} if it "
                "remains the best."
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
            plan=plan,
        )

    def internal_state(self) -> dict:
        state = self._model.summary(self.label)
        probability, mean_level = self.dirt_prior()
        state.update(
            weights=asdict(self.weights),
            dirt_probability_estimate=round(probability, 3),
            rooms_revealed_per_exploration=round(self.reveal_rate(), 3),
            mean_dirt_level_estimate=round(mean_level, 3),
            target=None if self._target is None else self.label(self._target),
            detour_justified_by_one_dirt_unit=round(self.weights.worthwhile_detour(), 2),
        )
        return state
