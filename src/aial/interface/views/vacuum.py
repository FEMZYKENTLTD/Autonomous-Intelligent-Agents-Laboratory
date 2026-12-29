"""Practical Exercise 1: the vacuum-cleaner simulation."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import streamlit as st

from aial.agents.model import WorldModel
from aial.agents.registry import AGENT_NAMES, AGENT_TYPES, create_agent
from aial.agents.utility_based import WEIGHT_PROFILES, UtilityWeights
from aial.analytics.benchmark import agent_factories
from aial.analytics.tables import comparison_table, short_agent_name
from aial.core.exceptions import AIALError
from aial.environments.grid import GridLayout
from aial.environments.scenarios import PRESETS, preset, random_scenario
from aial.environments.vacuum_world import SENSOR_MODES, VacuumScenario
from aial.interface import components, figures, state
from aial.learning.vacuum_training import LearnedPolicy
from aial.vacuum.comparison import compare_agents
from aial.vacuum.simulation import VacuumSimulation

SENSOR_HELP = {
    "local": "Only the current room (dirt + exits). Partially observable.",
    "adjacent": "Current room plus dirt in the neighbouring rooms.",
    "full": "Every room's dirt and exits (fully observable).",
}
REPRESENTATIONS = {
    "local": "Local features (transfers to any building)",
    "exact": "Exact layout state (up to 12 rooms)",
    "lab": "Policy trained in the Learning Laboratory",
}


@dataclass(frozen=True)
class Setup:
    scenario: VacuumScenario
    kind: str
    reflex_policy: str
    weights: UtilityWeights
    representation: str
    seed: int
    max_steps: int

    @property
    def signature(self) -> str:
        return json.dumps(
            [
                self.scenario.to_dict(),
                self.kind,
                self.reflex_policy,
                asdict(self.weights),
                self.representation,
                self.seed,
                self.max_steps,
            ],
            sort_keys=True,
        )


# -- setup panel ------------------------------------------------------------------------
def _source_scenario() -> VacuumScenario:
    source = st.radio("Building", ["Preset", "Random", "Upload JSON"], horizontal=True)
    if source == "Preset":
        key = st.selectbox(
            "Preset",
            list(PRESETS),
            index=2,
            format_func=lambda k: preset(k).name,
        )
        return preset(key)
    if source == "Random":
        columns = st.columns(2)
        rows = columns[0].number_input("Rows", 1, 12, 5)
        cols = columns[1].number_input("Columns", 1, 14, 6)
        obstacle = st.slider("Obstacle density", 0.0, 0.4, 0.2, 0.05)
        dirt = st.slider("Dirt density", 0.0, 1.0, 0.4, 0.05)
        carpet = st.slider("Carpet density", 0.0, 0.5, 0.1, 0.05)
        level = st.slider("Maximum dirt level", 1, 3, 1)
        columns = st.columns(2)
        seed = columns[0].number_input("Layout seed", 0, 10**6, 42)
        connected = columns[1].toggle(
            "All reachable", value=True, help="Off: obstacles may isolate some rooms."
        )
        return random_scenario(
            int(rows),
            int(cols),
            obstacle_density=obstacle,
            dirt_density=dirt,
            carpet_density=carpet,
            max_dirt_level=level,
            seed=int(seed),
            connected=connected,
        )
    upload = st.file_uploader("Scenario file", type="json")
    if upload is None:
        st.info("Upload a file downloaded from this page. Showing the apartment until then.")
        return preset("apartment")
    return VacuumScenario.from_dict(json.loads(upload.getvalue().decode("utf-8")))


def _customise(base: VacuumScenario) -> VacuumScenario:
    """Apply obstacle placement, start room, dirt distribution and sensor choices."""
    layout: GridLayout = base.layout
    cells = [(r, c) for r in range(layout.rows) for c in range(layout.cols)]
    free = [c for c in cells if c not in layout.obstacles]
    name = base.name
    with st.expander("Environment options"):
        sensor = st.selectbox(
            "Sensors",
            SENSOR_MODES,
            index=SENSOR_MODES.index(base.sensor),
            format_func=lambda s: f"{s}: {SENSOR_HELP[s]}",
            key=f"sensor_{name}",
        )
        start = st.selectbox(
            "Start room",
            free,
            index=free.index(base.start),
            format_func=layout.label,
            key=f"start_{name}",
        )
        extra = st.multiselect(
            "Add obstacles",
            [c for c in free if c != start],
            format_func=layout.label,
            key=f"obstacles_{name}",
        )
        for cell in extra:
            layout = layout.with_obstacle(cell)
        rooms = list(layout.free_cells)
        distribution = st.selectbox(
            "Dirt distribution",
            ["As defined", "Random", "Choose rooms"],
            key=f"dirtmode_{name}",
        )
        dirt = {cell: level for cell, level in base.dirt_map.items() if cell in rooms}
        if distribution == "Random":
            columns = st.columns(2)
            density = columns[0].slider("Share of dirty rooms", 0.0, 1.0, 0.5, 0.05)
            seed = columns[1].number_input("Dirt seed", 0, 10**6, 1)
            rng = random.Random(f"ui-dirt:{seed}")
            dirt = {cell: 1 for cell in rooms if rng.random() < density}
        elif distribution == "Choose rooms":
            chosen = st.multiselect(
                "Dirty rooms",
                rooms,
                default=[c for c in dirt],
                format_func=layout.label,
                key=f"dirtrooms_{name}",
            )
            dirt = {cell: dirt.get(cell, 1) for cell in chosen}
        spawn = st.slider(
            "Dirt re-appearance probability per action",
            0.0,
            0.2,
            base.dirt_spawn_rate,
            0.01,
            help="A dynamic environment: new dirt can appear in random rooms.",
            key=f"spawn_{name}",
        )
        battery = st.number_input(
            "Battery capacity (0 = unlimited)", 0, 10_000, int(base.battery or 0), key=f"bat_{name}"
        )
    return VacuumScenario(
        name=base.name,
        description=base.description,
        layout=layout,
        start=start,
        sensor=sensor,
        dirt_spawn_rate=spawn,
        seed=base.seed,
        battery=float(battery) if battery else None,
    ).with_dirt(dirt)


def _agent_options(scenario: VacuumScenario) -> tuple[str, str, UtilityWeights, str]:
    kind = st.selectbox(
        "Agent architecture", AGENT_TYPES, index=2, format_func=AGENT_NAMES.get, key="vac_kind"
    )
    reflex_policy, weights, representation = "random", WEIGHT_PROFILES["Balanced"], "local"
    if kind == "simple_reflex":
        reflex_policy = st.radio(
            "Movement when clean",
            ["random", "fixed"],
            format_func={"random": "Random exit", "fixed": "Fixed priority (can loop)"}.get,
        )
    elif kind == "utility_based":
        weights = _weights()
    elif kind == "learning":
        options = ["local", "exact"]
        lab: LearnedPolicy | None = st.session_state.get("lab_policy")
        if lab is not None and lab.supports(scenario):
            options.append("lab")
        representation = st.radio("Q-table", options, format_func=REPRESENTATIONS.get)
        rooms = len(scenario.layout.reachable_from(scenario.start))
        if representation == "exact" and rooms > 12:
            st.warning(f"{rooms} rooms is too many for the exact table; using local features.")
            representation = "local"
    return kind, reflex_policy, weights, representation


def _weights() -> UtilityWeights:
    profile = st.selectbox("Utility weights", [*WEIGHT_PROFILES, "Custom"], key="vac_profile")
    if profile != "Custom":
        weights = WEIGHT_PROFILES[profile]
    else:
        base = WEIGHT_PROFILES["Balanced"]
        weights = UtilityWeights(
            cleaning=st.slider("Reward per dirt unit cleaned", 0.0, 50.0, base.cleaning, 1.0),
            remaining=st.slider("Penalty per dirt unit left", 0.0, 200.0, base.remaining, 1.0),
            energy=st.slider("Cost per energy unit", 0.0, 5.0, base.energy, 0.1),
            movement=st.slider("Cost per floor-weighted travel", 0.0, 5.0, base.movement, 0.1),
            distance=st.slider("Cost per move", 0.0, 5.0, base.distance, 0.1),
            time=st.slider("Cost per time step", 0.0, 5.0, base.time, 0.1),
        )
    detour = weights.worthwhile_detour()
    st.caption(
        f"With these weights, going for one certain unit of dirt beats stopping when it "
        f"is up to {detour:.1f} hard-floor moves away."
    )
    return weights


def _setup() -> Setup:
    with st.container(border=True):
        st.subheader("Environment")
        scenario = _customise(_source_scenario())
        if scenario.description:
            st.caption(scenario.description)
    with st.container(border=True):
        st.subheader("Agent")
        kind, reflex_policy, weights, representation = _agent_options(scenario)
        columns = st.columns(2)
        seed = columns[0].number_input(
            "Random seed", 0, 10**6, 0, help="Used for random tie-breaks."
        )
        max_steps = columns[1].number_input("Step limit", 10, 5000, 500, step=10)
    return Setup(scenario, kind, reflex_policy, weights, representation, int(seed), int(max_steps))


def _build_policy(setup: Setup) -> LearnedPolicy | None:
    if setup.kind != "learning":
        return None
    if setup.representation == "lab":
        return st.session_state.get("lab_policy")
    return state.default_policy(setup.scenario, setup.representation)


def _build(setup: Setup) -> VacuumSimulation:
    agent = create_agent(
        setup.kind,
        labeler=setup.scenario.layout.label,
        seed=setup.seed,
        reflex_policy=setup.reflex_policy,
        weights=setup.weights,
        policy=_build_policy(setup),
    )
    return VacuumSimulation(setup.scenario, agent, max_steps=setup.max_steps)


# -- simulation controls -------------------------------------------------------------------
def _request_app_rerun() -> None:
    st.session_state.vac_rerun_app = True


def _toggle_running() -> None:
    st.session_state.vac_running = not st.session_state.vac_running
    st.session_state.vac_last_tick = 0.0
    _request_app_rerun()


def _step_once() -> None:
    st.session_state.vac_sim.step()


def _run_to_end() -> None:
    st.session_state.vac_sim.run()
    st.session_state.vac_running = False
    _request_app_rerun()


def _reset() -> None:
    st.session_state.vac_sim.reset()
    st.session_state.vac_running = False
    _request_app_rerun()


def _plan_from_here(simulation: VacuumSimulation) -> tuple:
    record = simulation.last_record
    if record is None:
        return ()
    plan = record.decision.plan
    here = simulation.env.position
    return plan[plan.index(here) :] if here in plan else ()


def _grids(simulation: VacuumSimulation) -> None:
    env = simulation.env
    agent = simulation.agent
    plan = _plan_from_here(simulation)
    left, right = st.columns(2)
    truth = figures.grid_figure(
        env.layout,
        agent=env.position,
        dirt=env.dirt,
        start=simulation.scenario.start,
        visited=env.visited,
        accessible=env.accessible(),
        plan=plan,
        title="Environment (ground truth)",
    )
    left.plotly_chart(truth, config=components.PLOTLY_CONFIG, key="vac_truth")
    if agent.model is not None:
        model, title = agent.model, "Agent's internal model"
    else:
        model = WorldModel()
        model.update(env.sense())
        title = "Reflex agent: current percept only"
    belief = figures.grid_figure(env.layout, agent=env.position, model=model, title=title)
    right.plotly_chart(belief, config=components.PLOTLY_CONFIG, key="vac_belief")
    components.legend(figures.GRID_LEGEND)


def _environment_editor() -> None:
    with st.expander("Change the environment while the agent is working"):
        simulation: VacuumSimulation = st.session_state.vac_sim
        env = simulation.env
        cells = [(r, c) for r in range(env.layout.rows) for c in range(env.layout.cols)]
        columns = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
        cell = columns[0].selectbox("Room", cells, format_func=env.layout.label, key="vac_edit")

        def change(action: str) -> None:
            target = st.session_state.vac_edit
            try:
                getattr(st.session_state.vac_sim.env, action)(target)
            except AIALError as error:
                st.session_state.vac_edit_error = str(error)

        columns[1].button("Add dirt", on_click=change, args=("add_dirt",), width="stretch")
        columns[2].button("Add obstacle", on_click=change, args=("add_obstacle",), width="stretch")
        columns[3].button(
            "Remove obstacle", on_click=change, args=("remove_obstacle",), width="stretch"
        )
        error = st.session_state.pop("vac_edit_error", None)
        if error:
            st.error(error)
        st.caption(
            "The agent only learns of a change through its sensors: with local sensors it cannot "
            "see new dirt in a room it has left. If it has already stopped, let it take another "
            "look."
        )
        if simulation.finished:
            st.button("Let the agent look again", on_click=simulation.resume)


def _live_panel() -> None:
    if st.session_state.pop("vac_rerun_app", False):
        st.rerun()
    simulation: VacuumSimulation = st.session_state.vac_sim
    running = st.session_state.vac_running

    if running and not simulation.finished:
        interval = 1.0 / st.session_state.get("vac_speed", 4)
        now = time.monotonic()
        if now - st.session_state.get("vac_last_tick", 0.0) >= 0.8 * interval:
            simulation.step()
            st.session_state.vac_last_tick = now
    if running and simulation.finished:
        st.session_state.vac_running = False
        st.rerun()

    columns = st.columns([1, 1, 1, 1, 2], vertical_alignment="bottom")
    columns[0].button(
        "Pause" if running else ("Resume" if simulation.records else "Start"),
        type="primary",
        on_click=_toggle_running,
        disabled=simulation.finished,
        width="stretch",
    )
    columns[1].button(
        "Step", on_click=_step_once, disabled=simulation.finished or running, width="stretch"
    )
    columns[2].button("Run to end", on_click=_run_to_end, disabled=simulation.finished, width="stretch")
    columns[3].button("Reset", on_click=_reset, width="stretch")
    columns[4].slider(
        "Speed (actions per second)", 1, 15, 4, key="vac_speed", on_change=_request_app_rerun
    )

    idle = "Paused" if simulation.records else "Ready"
    status = simulation.finish_reason or ("Running…" if running else idle)
    record = simulation.last_record
    st.caption(f"**{simulation.agent.name}** · decision {len(simulation.records)} · {status}")

    _grids(simulation)
    components.metrics_row(simulation.metrics())

    st.subheader("Explanation of the last decision")
    if record is None:
        st.info("Press **Step** or **Start**: every action will be explained here.")
    else:
        components.explanation_panel(components.decision_items(record))
        if record.decision.candidates:
            st.markdown("**Alternatives the agent evaluated**")
            components.candidates_table(record.decision)

    _environment_editor()
    with st.expander("Agent's internal state"):
        st.json(simulation.agent.internal_state() or {"memory": "none"}, expanded=2)
    with st.expander(f"Action history ({len(simulation.records)} decisions)"):
        log = pd.DataFrame(simulation.action_log())
        if log.empty:
            st.caption("No actions yet.")
        else:
            st.dataframe(log.iloc[::-1], hide_index=True, width="stretch", height=300)
            st.download_button(
                "Download action log (CSV)",
                log.to_csv(index=False),
                "aial_action_log.csv",
                "text/csv",
            )
    st.download_button(
        "Download this scenario (JSON)",
        json.dumps(simulation.scenario.to_dict(), indent=2),
        "aial_scenario.json",
        "application/json",
    )


# -- comparison -------------------------------------------------------------------------------
def _by_agent(table: pd.DataFrame) -> pd.DataFrame:
    """Metrics as rows and agents as columns, so that everything fits without scrolling."""

    def text(value: object) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return "—"
        if isinstance(value, (bool, np.bool_)):
            return "Yes" if value else "No"
        return f"{value:g}"

    wide = table.drop(columns="Relies on").set_index("Agent").astype(object)
    return pd.DataFrame(
        {"Measure": list(wide.columns)}
        | {short_agent_name(agent): [text(v) for v in wide.loc[agent]] for agent in wide.index}
    )


def _comparison(setup: Setup) -> None:
    st.markdown(
        "Each agent starts in an identical copy of the configured building (same layout, start, "
        "dirt and dirt re-appearance schedule) with the same step limit."
    )
    representation = setup.representation if setup.kind == "learning" else "local"
    if st.button("Compare all five agents", type="primary", key="vac_compare"):
        policy = _build_policy(setup) or state.default_policy(setup.scenario, representation)
        factories = agent_factories(
            policy,
            weights=setup.weights,
            reflex_policy=setup.reflex_policy,
            seed=setup.seed,
        )
        rows = compare_agents(setup.scenario, factories, max_steps=setup.max_steps)
        st.session_state.vac_comparison = (setup.signature, rows, policy.representation)
    stored = st.session_state.get("vac_comparison")
    if not stored or stored[0] != setup.signature:
        st.info("Run the comparison for the current configuration.")
        return
    _, rows, used = stored
    relies = "; ".join(f"{short_agent_name(r.agent)}: {r.assumptions}" for r in rows)
    table = comparison_table(rows)
    st.dataframe(_by_agent(table), hide_index=True, width="stretch", height="content")
    short = table.assign(Agent=[short_agent_name(a) for a in table["Agent"]])
    finished = short.dropna(subset=["Actions until clean"])
    left, right = st.columns(2)
    left.plotly_chart(
        figures.bar_figure(finished, "Agent", "Actions until clean", "Actions until all clean"),
        config=components.PLOTLY_CONFIG,
    )
    right.plotly_chart(
        figures.bar_figure(
            finished, "Agent", "Energy until clean", "Energy until all clean", "#00897B"
        ),
        config=components.PLOTLY_CONFIG,
    )
    missing = [r.agent for r in rows if r.metrics.steps_to_clean is None]
    if missing:
        st.warning(f"Did not clean every accessible room: {', '.join(missing)}.")
    st.markdown(
        f"""
**Reading the results**

- *Actions until clean* counts actions up to the moment the building became clean; an agent that
  cannot tell it is finished (the reflex agent) keeps acting until the step limit.
- The agents do not use the same assumptions ({relies}). The learning agent uses a Q-table
  trained beforehand ({used} representation), a cost the others do not pay.
- *ms per decision* is measured on this machine and only indicates relative computation.
- One building is one sample; use **Performance Analytics** to compare over many buildings.
"""
    )


def render() -> None:
    st.title("Vacuum Cleaner Simulation")
    st.caption(
        "Practical Exercise 1 — identify whether a room is dirty or clean and select an "
        "appropriate action."
    )
    state.get("vac_running", False)
    left, right = st.columns([1, 2.6], gap="medium")
    with left:
        try:
            setup = _setup()
        except (AIALError, json.JSONDecodeError, UnicodeDecodeError) as error:
            st.error(f"Invalid environment: {error}")
            st.stop()
    if st.session_state.get("vac_signature") != setup.signature:
        st.session_state.vac_sim = _build(setup)
        st.session_state.vac_signature = setup.signature
        st.session_state.vac_running = False
    with right:
        simulation_tab, comparison_tab, rules_tab = st.tabs(
            ["Simulation", "Compare all five agents", "Energy and rules"]
        )
        with simulation_tab:
            interval = None
            if st.session_state.vac_running:
                interval = 1.0 / st.session_state.get("vac_speed", 4)
            st.fragment(_live_panel, run_every=interval)()
        with comparison_tab:
            _comparison(setup)
        with rules_tab:
            st.markdown(
                """
| Event | Energy | Effect |
|---|---|---|
| Move into a hard-floor room | 1 | agent moves |
| Move into a carpeted room | 2 | agent moves |
| Bump into a wall or obstacle | 1 | move fails, bump sensor fires |
| SUCK | 2 | removes one dirt unit (wasted if the room is clean) |
| STOP | 0 | the agent halts |

The **environment** measures performance (completion, actions, energy, coverage); agents only see
percepts. A run ends when the agent stops, the battery is empty or the step limit is reached.
"""
            )
