"""Step through a finished run, decision by decision."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from aial.agents.model import WorldModel
from aial.core.agent import Agent
from aial.environments.vacuum_world import VacuumScenario
from aial.interface import components, figures
from aial.vacuum.simulation import VacuumSimulation


def replay_viewer(
    scenario: VacuumScenario,
    factory: Callable[[], Agent],
    key: str,
    max_steps: int = 500,
) -> None:
    """Replay is exact because scenarios and agents are deterministic for a given seed."""
    full = VacuumSimulation(scenario, factory(), max_steps=max_steps).run()
    total = len(full.records)
    metrics = full.metrics()
    st.caption(
        f"Whole run: {total} decisions, {metrics.steps} actions, energy {metrics.energy:g}, "
        f"{'all accessible rooms clean' if metrics.complete else 'not finished'}. "
        f"{full.finish_reason}"
    )
    index = st.slider("Decision number", 1, total, 1, key=key) if total > 1 else 1
    simulation = VacuumSimulation(scenario, factory(), max_steps=max_steps).run(max_decisions=index)
    env, agent = simulation.env, simulation.agent
    record = simulation.last_record
    plan = record.decision.plan
    plan = plan[plan.index(env.position) :] if env.position in plan else ()
    left, right = st.columns(2)
    left.plotly_chart(
        figures.grid_figure(
            env.layout,
            agent=env.position,
            dirt=env.dirt,
            start=scenario.start,
            visited=env.visited,
            accessible=env.accessible(),
            plan=plan,
            title=f"Environment after decision {index}",
        ),
        config=components.PLOTLY_CONFIG,
        key=f"{key}_truth",
    )
    if agent.model is None:
        model = WorldModel()
        model.update(env.sense())
        title = "Knows only the current percept"
    else:
        model, title = agent.model, "Internal model at that decision"
    right.plotly_chart(
        figures.grid_figure(env.layout, agent=env.position, model=model, title=title),
        config=components.PLOTLY_CONFIG,
        key=f"{key}_belief",
    )
    components.legend(figures.GRID_LEGEND)
    components.explanation_panel(components.decision_items(record))
