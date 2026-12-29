"""The Learning Agent Laboratory: Q-learning and supervised imitation, for real."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from aial.agents.goal_based import GoalBasedAgent
from aial.algorithms.search import ucs
from aial.content.theory import Q_LEARNING
from aial.core.exceptions import AIALError
from aial.environments.maps import DEFAULT_ENDPOINTS, map_preset
from aial.environments.scenarios import preset, random_scenario
from aial.interface import components, figures
from aial.interface.replay import replay_viewer
from aial.learning.encoders import VACUUM_ACTIONS
from aial.learning.imitation import train_imitation
from aial.learning.navigation_training import NavigationConfig, greedy_route, train_navigation
from aial.learning.vacuum_training import (
    LearnedPolicy,
    RewardModel,
    TrainingConfig,
    optimal_cost,
    train_exact_policy,
    train_local_policy,
)
from aial.vacuum.simulation import VacuumSimulation

EXACT_BUILDINGS = {
    "classic": "Classic two-room world",
    "studio": "Studio flat (3x3)",
    "random": "Random 3x4 building",
}


def _teacher_steps(policy: LearnedPolicy) -> float:
    """Mean actions of the goal-based planner on the policy's held-out situations."""
    totals = []
    for scenario in policy.evaluation_scenarios:
        simulation = VacuumSimulation(
            scenario, GoalBasedAgent(scenario.layout.label), max_steps=policy.config.max_steps
        ).run()
        totals.append(simulation.metrics().steps)
    return sum(totals) / len(totals)


def _training_controls() -> None:
    representation = st.radio(
        "State representation",
        ["local", "exact"],
        format_func={"local": "Local features", "exact": "Exact layout state"}.get,
        help="Local: a tiny table that transfers to new buildings. Exact: one building only.",
    )
    building = None
    if representation == "exact":
        key = st.selectbox("Building", list(EXACT_BUILDINGS), 1, format_func=EXACT_BUILDINGS.get)
        if key == "random":
            seed = st.number_input("Building seed", 0, 10**6, 5)
            building = random_scenario(3, 4, obstacle_density=0.15, dirt_density=0.5, seed=seed)
        else:
            building = preset(key)
    with st.form("qlearning"):
        default_episodes = 4000 if representation == "exact" else 1500
        episodes = st.number_input("Training episodes", 1, 50_000, default_episodes, step=500)
        columns = st.columns(2)
        alpha = columns[0].slider("Learning rate α", 0.01, 1.0, 0.2, 0.01)
        gamma = columns[1].slider("Discount γ", 0.0, 1.0, 0.95, 0.01)
        columns = st.columns(2)
        eps_start = columns[0].slider("Start ε", 0.0, 1.0, 1.0, 0.05)
        eps_end = columns[1].slider("Final ε", 0.0, 1.0, 0.05, 0.01)
        decay = st.slider("Share of episodes over which ε anneals", 0.05, 1.0, 0.7, 0.05)
        columns = st.columns(2)
        max_steps = columns[0].number_input(
            "Step limit per episode", 10, 1000, 120 if representation == "exact" else 150
        )
        dirt = columns[1].slider("Dirt probability", 0.05, 1.0, 0.5, 0.05)
        seed = st.number_input("Random seed", 0, 10**6, 7)
        submitted = st.form_submit_button("Train", type="primary", width="stretch")
    if not submitted:
        return
    try:
        config = TrainingConfig(
            episodes=int(episodes),
            alpha=alpha,
            gamma=gamma,
            epsilon_start=eps_start,
            epsilon_end=eps_end,
            epsilon_decay=decay,
            max_steps=int(max_steps),
            dirt_probability=dirt,
            seed=int(seed),
            evaluate_every=max(1, int(episodes) // 30),
        )
        bar = st.progress(0.0, "Training…")

        def progress(fraction: float) -> None:
            bar.progress(fraction, f"Training… {fraction:.0%}")

        if representation == "exact":
            policy = train_exact_policy(building, config, progress)
        else:
            policy = train_local_policy(config, progress=progress)
        bar.empty()
        st.session_state.lab_policy = policy
        st.session_state.lab_teacher = _teacher_steps(policy)
    except AIALError as error:
        st.error(str(error))


def _results(policy: LearnedPolicy) -> None:
    before, after = policy.before_after()
    st.markdown(
        f"**Trained:** {policy.config.episodes:,} episodes, {policy.table.updates:,} Q-updates, "
        f"{len(policy.table):,} states, {policy.table.entries():,} stored values in "
        f"{policy.history.seconds:.1f} s. Evaluation is greedy (ε = 0) on "
        f"{len(policy.evaluation_scenarios)} held-out "
        + ("dirt layouts." if policy.representation == "exact" else "buildings never trained on.")
    )
    columns = st.columns(4)
    columns[0].metric(
        "Completion rate",
        f"{after.completion_rate:.0%}",
        f"{100 * (after.completion_rate - before.completion_rate):+.0f} pts vs untrained",
    )
    columns[1].metric(
        "Mean actions",
        f"{after.mean_steps:.1f}",
        f"{after.mean_steps - before.mean_steps:+.1f}",
        delta_color="inverse",
    )
    columns[2].metric(
        "Mean energy",
        f"{after.mean_energy:.1f}",
        f"{after.mean_energy - before.mean_energy:+.1f}",
        delta_color="inverse",
    )
    columns[3].metric(
        "Mean reward", f"{after.mean_reward:.1f}", f"{after.mean_reward - before.mean_reward:+.1f}"
    )
    teacher = st.session_state.get("lab_teacher")
    if teacher is not None:
        note = f"Goal-based planner on the same situations: **{teacher:.1f}** actions on average."
        rooms = [
            len(s.layout.reachable_from(s.start)) for s in policy.evaluation_scenarios
        ]
        if policy.representation == "exact" and max(rooms) <= 16:
            best = sum(optimal_cost(s) for s in policy.evaluation_scenarios) / len(rooms)
            note += (
                f" Optimal for an agent that cannot see dirt elsewhere (visit every room, suck "
                f"each dirt unit): **{best:.1f}**."
            )
        st.markdown(note)

    left, right = st.columns(2)
    left.plotly_chart(
        figures.training_figure(policy.history, "reward"), config=components.PLOTLY_CONFIG
    )
    right.plotly_chart(
        figures.training_figure(policy.history, "steps"), config=components.PLOTLY_CONFIG
    )
    left, right = st.columns(2)
    left.plotly_chart(
        figures.evaluation_figure(policy.history, "completion_rate"), config=components.PLOTLY_CONFIG
    )
    right.plotly_chart(
        figures.evaluation_figure(policy.history, "mean_steps"), config=components.PLOTLY_CONFIG
    )
    _q_table(policy)


def _q_table(policy: LearnedPolicy) -> None:
    st.subheader("Inside the Q-table")
    table = policy.table
    encoder = policy.encoder_for(policy.training_scenario or policy.evaluation_scenarios[0])
    states = sorted(table.states(), key=lambda s: -table.visits[s])[:15]
    rows = []
    for s in states:
        values = table.values(s, VACUUM_ACTIONS)
        rows.append(
            {
                **encoder.columns(s),
                "Updates": table.visits[s],
                **{a.value: round(v, 2) for a, v in zip(VACUUM_ACTIONS, values)},
                "Greedy": "/".join(a.value for a in table.best_actions(s, VACUUM_ACTIONS)),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")
    legend = (
        " Neighbours are listed UP, RIGHT, DOWN, LEFT: # wall, \u2713 checked, \u25cf pending "
        "(dirty or unexplored)."
        if encoder.key == "local"
        else ""
    )
    st.caption(f"The 15 most frequently updated states, with the learned value of each action.{legend}")


def _watch(policy: LearnedPolicy) -> None:
    st.subheader("Watch the trained agent")
    index = st.number_input(
        "Held-out situation", 1, len(policy.evaluation_scenarios), 1, key="lab_situation"
    )
    scenario = policy.evaluation_scenarios[int(index) - 1]
    replay_viewer(
        scenario,
        lambda: policy.make_agent(labeler=scenario.layout.label),
        key=f"lab_replay_{index}_{policy.table.updates}",
        max_steps=policy.config.max_steps,
    )


def _route_learning() -> None:
    st.markdown(
        "Here Q-learning learns a route **without a map**: the state is the current location, the "
        "actions are its connections and the reward is the negative travel cost plus a bonus for "
        "arriving. Uniform-cost search (which does use the map) provides the benchmark."
    )
    left, right = st.columns([1, 2.6])
    with left:
        key = st.selectbox("Map", ["campus", "romania", "teaching"], key="route_map")
        graph = map_preset(key)
        start_default, goal_default = DEFAULT_ENDPOINTS[key]
        nodes = graph.nodes
        start = st.selectbox("Start", nodes, nodes.index(start_default), key=f"rs_{key}")
        goal = st.selectbox("Destination", nodes, nodes.index(goal_default), key=f"rg_{key}")
        episodes = st.number_input("Episodes", 1, 20_000, 800, step=100, key="route_episodes")
        alpha = st.slider("Learning rate α", 0.05, 1.0, 0.5, 0.05, key="route_alpha")
        seed = st.number_input("Seed", 0, 10**6, 3, key="route_seed")
        train_now = st.button("Learn the route", type="primary", key="route_train")
    if train_now:
        if start == goal:
            right.warning("Choose a destination different from the start.")
            return
        try:
            result = train_navigation(
                graph,
                start,
                goal,
                NavigationConfig(episodes=int(episodes), alpha=alpha, seed=int(seed)),
            )
        except AIALError as error:
            right.error(str(error))
            return
        st.session_state.route_training = (key, result)
    stored = st.session_state.get("route_training")
    if not stored or stored[0] != key:
        return
    result = stored[1]
    with right:
        optimal = ucs(graph, result.start, result.goal, record_trace=False)
        route = greedy_route(graph, result.table, result.start, result.goal)
        learned = None if route is None else graph.path_cost(route)
        columns = st.columns(3)
        columns[0].metric("Learned route cost", "not found" if learned is None else f"{learned:g}")
        columns[1].metric("Optimal cost (UCS)", f"{optimal.cost:g}")
        columns[2].metric("Q-updates", f"{result.table.updates:,}")
        costs = pd.Series(result.episode_costs)
        frame = pd.DataFrame(
            {
                "Episode": range(1, len(costs) + 1),
                "Travel cost (mean of 20)": costs.rolling(20, min_periods=1).mean(),
                "Optimal": optimal.cost,
            }
        )
        st.line_chart(frame, x="Episode", y=["Travel cost (mean of 20)", "Optimal"], height=260)
        st.plotly_chart(
            figures.graph_figure(
                graph,
                start=result.start,
                goal=result.goal,
                route=route or (),
                height=420,
                title="Greedy route after learning",
            ),
            config=components.PLOTLY_CONFIG,
        )


def _imitation() -> None:
    st.markdown(
        "**Supervised learning from demonstration.** The goal-based agent is the teacher; each of "
        "its decisions is a labelled example and a decision tree learns condition-action rules "
        "from them. Unlike Q-learning it needs a teacher. The *guidance* features tell the tree "
        "which way the nearest unfinished room lies; without them it only sees its neighbours."
    )
    columns = st.columns(3)
    count = columns[0].number_input("Demonstration buildings", 10, 400, 150, step=10)
    depth = columns[1].number_input("Maximum tree depth", 1, 20, 8)
    if columns[2].button("Train both trees", type="primary"):
        training = [
            random_scenario(4, 5, obstacle_density=0.2, dirt_density=0.5, seed=500 + i)
            for i in range(int(count))
        ]
        testing = [
            random_scenario(4, 5, obstacle_density=0.2, dirt_density=0.5, seed=10_000 + i)
            for i in range(40)
        ]
        with st.spinner("Collecting demonstrations and fitting trees…"):
            st.session_state.imitation = [
                train_imitation(training, testing, include_guidance=g, max_depth=int(depth))
                for g in (True, False)
            ]
    results = st.session_state.get("imitation")
    if not results:
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Features": "with guidance" if r.include_guidance else "local only",
                    "Examples": r.training_examples,
                    "Test accuracy (teacher's action)": f"{r.test_accuracy:.1%}",
                    "Learner completes": f"{r.learner_completion:.0%}",
                    "Learner mean actions": round(r.learner_mean_steps, 1),
                    "Teacher mean actions": round(r.teacher_mean_steps, 1),
                }
                for r in results
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Tested on 40 buildings the trees never saw. High accuracy on single decisions can still "
        "mean poor behaviour, because one wrong move changes every later observation."
    )
    for r in results:
        label = "with guidance" if r.include_guidance else "local features only"
        with st.expander(f"Learned rules ({label})"):
            st.code(r.rules, language="text")


def _theory() -> None:
    rewards = RewardModel()
    st.markdown(
        f"""
**Q-learning update** (Watkins & Dayan, 1992):
`{Q_LEARNING['update']}`

- **α** {Q_LEARNING['alpha']}
- **γ** {Q_LEARNING['gamma']}
- **ε** {Q_LEARNING['epsilon']} It is annealed linearly during training.

**Reward model (the critic)**

| Event | Reward |
|---|---|
| Suck removes a dirt unit | {rewards.clean_dirt:+g} |
| Suck in a clean room | {rewards.wasted_suck:+g} |
| Move | {rewards.move_per_energy:+g} × floor energy |
| Bump into a wall/obstacle | {rewards.bump:+g} |
| A room becomes confirmed clean | {rewards.new_clean_room:+g} |
| Everything reachable is clean (episode ends) | {rewards.completion:+g} |

**Parts of the learning agent:** performance element (ε-greedy choice from the table), learning
element (the update above), critic (the reward model) and problem generator (exploration).

**Convergence.** {Q_LEARNING['convergence']}

**Limitations.** {Q_LEARNING['limitations']} The local-feature representation includes a
hand-designed *guidance* feature computed from the agent's map, so part of the navigation ability
is engineered rather than learned; the exact representation has no such help but only fits one
building.
"""
    )


def render() -> None:
    st.title("Learning Agent Laboratory")
    st.caption("Train, inspect and test agents that learn from experience.")
    vacuum, route, imitation, theory = st.tabs(
        ["Vacuum Q-learning", "Route Q-learning", "Supervised imitation", "Theory and limits"]
    )
    with vacuum:
        left, right = st.columns([1, 2.6], gap="medium")
        with left:
            with st.container(border=True):
                _training_controls()
        with right:
            policy = st.session_state.get("lab_policy")
            if policy is None:
                st.info(
                    "Set the parameters and press **Train**. Training runs here, in this session; "
                    "the trained table can then be used on the Vacuum Simulation page."
                )
            else:
                _results(policy)
                _watch(policy)
    with route:
        _route_learning()
    with imitation:
        _imitation()
    with theory:
        _theory()
