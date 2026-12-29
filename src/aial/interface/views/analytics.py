"""Performance of the agents and search algorithms over many problems."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from aial.agents.utility_based import WEIGHT_PROFILES
from aial.analytics.benchmark import (
    agent_factories,
    benchmark_agents,
    benchmark_search,
    random_suite,
    summarise_agents,
    summarise_search,
)
from aial.analytics.tables import short_agent_name
from aial.environments.maps import map_preset
from aial.environments.vacuum_world import SENSOR_MODES
from aial.interface import components, figures, state

SIZES = {"4x4": (4, 4), "5x5": (5, 5), "4x6": (4, 6), "6x6": (6, 6), "8x8": (8, 8)}


def _agent_benchmark() -> None:
    with st.form("benchmark_form"):
        columns = st.columns(4)
        count = columns[0].number_input("Buildings", 5, 500, 60, step=5)
        sizes = columns[1].multiselect("Sizes", list(SIZES), ["4x4", "5x5", "4x6", "6x6"])
        sensor = columns[2].selectbox("Sensors", SENSOR_MODES)
        max_steps = columns[3].number_input("Step limit", 50, 5000, 500, step=50)
        columns = st.columns(4)
        obstacle = columns[0].slider("Obstacle density", 0.0, 0.4, 0.2, 0.05)
        dirt = columns[1].slider("Dirt density", 0.05, 1.0, 0.4, 0.05)
        battery = columns[2].number_input("Battery (0 = unlimited)", 0, 10_000, 0, step=5)
        profile = columns[3].selectbox("Utility weights", list(WEIGHT_PROFILES))
        run = st.form_submit_button("Run benchmark", type="primary")
    if run:
        if not sizes:
            st.error("Choose at least one building size.")
            return
        policy = state.local_policy(sensor)
        suite = random_suite(
            int(count),
            sizes=tuple(SIZES[s] for s in sizes),
            obstacle_density=obstacle,
            dirt_density=dirt,
            sensor=sensor,
        )
        if battery:
            suite = [replace(s, battery=float(battery)) for s in suite]
        bar = st.progress(0.0, "Running agents…")
        results = benchmark_agents(
            suite,
            agent_factories(policy, weights=WEIGHT_PROFILES[profile]),
            max_steps=int(max_steps),
            progress=lambda f: bar.progress(f, f"Running agents… {f:.0%}"),
        )
        bar.empty()
        st.session_state.agent_runs = (
            f"{count} buildings, {sensor} sensors, step limit {max_steps}, "
            f"battery {battery or 'unlimited'}, {profile} utility weights",
            results,
        )
    stored = st.session_state.get("agent_runs")
    if not stored:
        st.info("Configure a suite of random buildings and press **Run benchmark**.")
        return
    description, results = stored
    summary = summarise_agents(results)
    st.caption(
        f"{description}. Buildings are reproducible (seeds 500,000+) and never used in training."
    )
    st.dataframe(summary, hide_index=True, width="stretch")
    short = summary.assign(Agent=[short_agent_name(a) for a in summary["Agent"]])
    columns = st.columns(3)
    columns[0].plotly_chart(
        figures.bar_figure(short, "Agent", "Completion %", "Completion rate (%)"),
        config=components.PLOTLY_CONFIG,
    )
    if battery:
        removed = results.groupby("agent", sort=False)["dirt_units_removed"].mean().round(2)
        frame = removed.reset_index()
        frame["agent"] = [short_agent_name(a) for a in frame["agent"]]
        columns[1].plotly_chart(
            figures.bar_figure(
                frame, "agent", "dirt_units_removed", "Mean dirt units removed", "#00897B"
            ),
            config=components.PLOTLY_CONFIG,
        )
        columns[2].plotly_chart(
            figures.bar_figure(short, "Agent", "Energy (total)", "Mean energy used", "#6D4C41"),
            config=components.PLOTLY_CONFIG,
        )
    else:
        done = short.dropna(subset=["Actions until clean"])
        columns[1].plotly_chart(
            figures.bar_figure(
                done, "Agent", "Actions until clean", "Mean actions until clean", "#00897B"
            ),
            config=components.PLOTLY_CONFIG,
        )
        columns[2].plotly_chart(
            figures.bar_figure(
                done, "Agent", "Energy until clean", "Mean energy until clean", "#6D4C41"
            ),
            config=components.PLOTLY_CONFIG,
        )
    completed = results[results["complete"]]
    if len(completed):
        completed = completed.assign(
            agent=[short_agent_name(a) for a in completed["agent"]],
            steps_to_clean=completed["steps_to_clean"].astype(float),
        )
        st.plotly_chart(
            figures.box_figure(
                completed, "agent", "steps_to_clean", "Distribution of actions until clean"
            ),
            config=components.PLOTLY_CONFIG,
        )
    st.download_button(
        "Download all runs (CSV)", results.to_csv(index=False), "aial_benchmark.csv", "text/csv"
    )


def _search_benchmark() -> None:
    key = st.selectbox("Map", ["campus", "romania", "teaching"], key="analytics_map")
    if st.button("Solve every start-destination pair", type="primary"):
        graph = map_preset(key)
        with st.spinner("Searching…"):
            st.session_state.search_benchmark = (key, benchmark_search(graph))
    stored = st.session_state.get("search_benchmark")
    if not stored or stored[0] != key:
        return
    runs = stored[1]
    summary = summarise_search(runs)
    st.dataframe(summary, hide_index=True, width="stretch")
    short = summary.assign(
        Algorithm=summary["Algorithm"].str.replace("-First Search", "-first").str.replace(
            " Search", ""
        )
    )
    columns = st.columns(2)
    columns[0].plotly_chart(
        figures.bar_figure(short, "Algorithm", "Cheapest route %", "Cheapest route found (%)"),
        config=components.PLOTLY_CONFIG,
    )
    columns[1].plotly_chart(
        figures.bar_figure(
            short, "Algorithm", "Mean nodes expanded", "Mean nodes expanded", "#00897B"
        ),
        config=components.PLOTLY_CONFIG,
    )
    st.download_button(
        "Download all pairs (CSV)", runs.to_csv(index=False), f"aial_search_{key}.csv", "text/csv"
    )


def render() -> None:
    st.title("Agent Performance Analytics")
    st.caption("One run is an anecdote; these pages measure many reproducible problems.")
    agents, search = st.tabs(["Five agents across many buildings", "Search across all pairs"])
    with agents:
        _agent_benchmark()
    with search:
        _search_benchmark()
