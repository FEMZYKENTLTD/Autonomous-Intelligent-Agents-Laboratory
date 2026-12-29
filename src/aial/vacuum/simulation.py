"""Run one agent in one vacuum scenario and measure its performance."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from aial.core.actions import Action
from aial.core.agent import Agent
from aial.core.decision import ActionResult, Decision
from aial.core.percept import Percept
from aial.environments.vacuum_world import VacuumEnvironment, VacuumScenario

DEFAULT_MAX_STEPS = 500


@dataclass(frozen=True)
class StepRecord:
    index: int  # 1-based decision number
    percept: Percept
    decision: Decision
    result: ActionResult
    remaining_dirty: int
    energy: float


@dataclass(frozen=True)
class Metrics:
    """Performance measure of a run (measured by the environment, not the agent)."""

    total_rooms: int
    accessible_rooms: int
    initial_dirty_rooms: int
    rooms_cleaned: int
    remaining_dirty_rooms: int
    dirt_units_removed: int
    movements: int
    bumps: int
    cleaning_actions: int
    wasted_cleaning_actions: int
    energy: float
    steps: int
    visited_rooms: int
    complete: bool
    agent_declared_done: bool
    steps_to_clean: int | None
    energy_to_clean: float | None
    cleaning_efficiency: float  # dirt units removed per action taken
    movement_efficiency: float  # newly visited rooms per movement
    coverage: float  # visited rooms / accessible rooms

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def completion_status(self) -> str:
        return "Complete" if self.complete else "Incomplete"


class VacuumSimulation:
    """Perceive-decide-act loop with full step records.

    The run ends when the agent chooses STOP, the battery runs out, ``max_steps``
    actions have been executed or (if ``stop_when_clean``) the environment
    observes that every accessible room is clean.
    """

    def __init__(
        self,
        scenario: VacuumScenario,
        agent: Agent,
        max_steps: int = DEFAULT_MAX_STEPS,
        stop_when_clean: bool = False,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.scenario = scenario
        self.agent = agent
        self.max_steps = max_steps
        self.stop_when_clean = stop_when_clean
        self.env = VacuumEnvironment(scenario)
        self.reset()

    def reset(self) -> None:
        self.env.reset()
        self.agent.reset()
        self.records: list[StepRecord] = []
        self.finish_reason: str | None = None
        self._accessible_at_start = len(self.env.accessible())
        self._initial_dirty = len(self.env.dirty_accessible())
        self._steps_to_clean: int | None = 0 if self.env.is_clean() else None
        self._energy_to_clean: float | None = 0.0 if self.env.is_clean() else None

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    @property
    def last_record(self) -> StepRecord | None:
        return self.records[-1] if self.records else None

    def resume(self) -> None:
        """Give a halted agent another perceive-decide-act cycle.

        Used after the environment has been changed (for example new dirt); the
        agent keeps its memory. An exhausted battery cannot be resumed.
        """
        if self.finish_reason and "battery" not in self.finish_reason:
            if self.env.step_count >= self.max_steps:
                self.max_steps += DEFAULT_MAX_STEPS
            self.finish_reason = None

    def step(self) -> StepRecord | None:
        """Execute one perceive-decide-act cycle; return ``None`` once finished."""
        if self.finished:
            return None
        percept = self.env.sense()
        decision = self.agent.act(percept)
        result = self.env.execute(decision.action)
        self.agent.feedback(result)
        record = StepRecord(
            index=len(self.records) + 1,
            percept=percept,
            decision=decision,
            result=result,
            remaining_dirty=len(self.env.dirty_accessible()),
            energy=self.env.energy_used,
        )
        self.records.append(record)

        if self._steps_to_clean is None and self.env.is_clean():
            self._steps_to_clean = self.env.step_count
            self._energy_to_clean = self.env.energy_used

        if decision.action is Action.STOP:
            self.finish_reason = "The agent stopped."
        elif not result.success and not result.bumped:
            self.finish_reason = "The battery is exhausted."
        elif self.env.step_count >= self.max_steps:
            self.finish_reason = f"Step limit of {self.max_steps} reached."
        elif self.stop_when_clean and self.env.is_clean():
            self.finish_reason = "All accessible rooms are clean (halted by the simulator)."
        return record

    def run(self, max_decisions: int | None = None) -> VacuumSimulation:
        """Step until finished (or for at most ``max_decisions`` decisions)."""
        count = 0
        while not self.finished and (max_decisions is None or count < max_decisions):
            self.step()
            count += 1
        return self

    def metrics(self) -> Metrics:
        env = self.env
        moves = [r for r in self.records if r.result.action.is_move]
        sucks = [r for r in self.records if r.result.action is Action.SUCK]
        movements = sum(1 for r in moves if r.result.success)
        removed = sum(r.result.dirt_removed for r in sucks)
        actions = env.step_count
        visited = len(env.visited)
        return Metrics(
            total_rooms=len(env.layout.free_cells),
            accessible_rooms=self._accessible_at_start,
            initial_dirty_rooms=self._initial_dirty,
            rooms_cleaned=len(env.cleaned_rooms),
            remaining_dirty_rooms=len(env.dirty_accessible()),
            dirt_units_removed=removed,
            movements=movements,
            bumps=sum(1 for r in moves if r.result.bumped),
            cleaning_actions=len(sucks),
            wasted_cleaning_actions=sum(1 for r in sucks if r.result.dirt_removed == 0),
            energy=env.energy_used,
            steps=actions,
            visited_rooms=visited,
            complete=env.is_clean(),
            agent_declared_done=bool(self.records)
            and self.records[-1].decision.action is Action.STOP,
            steps_to_clean=self._steps_to_clean,
            energy_to_clean=self._energy_to_clean,
            cleaning_efficiency=removed / actions if actions else 0.0,
            movement_efficiency=(visited - 1) / movements if movements else 0.0,
            coverage=visited / self._accessible_at_start if self._accessible_at_start else 1.0,
        )

    def action_log(self) -> list[dict]:
        label = self.env.layout.label
        return [
            {
                "step": r.index,
                "room": label(r.result.position_before),
                "percept": r.percept.status,
                "action": r.decision.action.value,
                "rule": r.decision.rule,
                "outcome": r.result.message,
                "energy": r.energy,
                "dirty_left": r.remaining_dirty,
            }
            for r in self.records
        ]
