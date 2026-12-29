"""Compare agents under identical conditions.

Every agent receives a fresh environment built from the same immutable
scenario, so layout, start, dirt and dirt re-appearance schedule are identical.
Agents differ in the assumptions they need (memory, a search procedure, weights
or prior training), which is reported alongside the measurements.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from aial.core.agent import Agent
from aial.environments.vacuum_world import VacuumScenario
from aial.vacuum.simulation import DEFAULT_MAX_STEPS, Metrics, VacuumSimulation

AgentFactory = Callable[[VacuumScenario], Agent]

ASSUMPTIONS: dict[str, str] = {
    "simple_reflex": "current percept only",
    "model_based": "memory of observed rooms",
    "goal_based": "memory + goal + breadth-first planning",
    "utility_based": "memory + utility weights + cheapest-route planning",
    "learning": "memory + prior training (Q-table)",
}


@dataclass(frozen=True)
class ComparisonRow:
    agent: str
    kind: str
    metrics: Metrics
    finish_reason: str
    decision_ms: float  # mean wall-clock time per decision, for orientation only
    assumptions: str
    simulation: VacuumSimulation


def compare_agents(
    scenario: VacuumScenario,
    factories: Mapping[str, AgentFactory],
    max_steps: int = DEFAULT_MAX_STEPS,
    stop_when_clean: bool = False,
) -> list[ComparisonRow]:
    rows = []
    for name, factory in factories.items():
        agent = factory(scenario)
        simulation = VacuumSimulation(scenario, agent, max_steps, stop_when_clean)
        started = time.perf_counter()
        simulation.run()
        elapsed = time.perf_counter() - started
        rows.append(
            ComparisonRow(
                agent=name,
                kind=agent.kind,
                metrics=simulation.metrics(),
                finish_reason=simulation.finish_reason or "",
                decision_ms=1000 * elapsed / max(1, len(simulation.records)),
                assumptions=ASSUMPTIONS.get(agent.kind, ""),
                simulation=simulation,
            )
        )
    return rows
