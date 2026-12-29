"""BFS, DFS, UCS and A* side by side on the same problem."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from aial.algorithms.search import ALGORITHM_TITLES, ALGORITHMS
from aial.analytics.benchmark import benchmark_search, summarise_search
from aial.analytics.tables import search_table
from aial.content.theory import ALGORITHM_THEORY
from aial.core.exceptions import AIALError
from aial.interface import components, figures
from aial.interface.views.destination import problem_setup
from aial.navigation.comparison import compare_algorithms

SHORT = {"bfs": "BFS", "dfs": "DFS", "ucs": "UCS", "astar": "A*"}
# "A*" must be escaped inside Markdown, where "*" starts emphasis
MARKDOWN = {key: name.replace("*", r"\*") for key, name in SHORT.items()}


def _observations(runs: dict) -> list[str]:
    solved = {k: r for k, r in runs.items() if r.result.found}
    if not solved:
        return ["No algorithm found a route: the destination cannot be reached."]
    notes = []
    best = min(r.result.cost for r in solved.values())
    cheapest = [SHORT[k] for k, r in solved.items() if r.result.cost <= best + 1e-9]
    notes.append(f"Cheapest route found here (cost {best:g}): {', '.join(cheapest)}.")
    dearer = [
        f"{SHORT[k]} {r.result.cost:g} ({r.cost_ratio:.2f}×)"
        for k, r in solved.items()
        if r.result.cost > best + 1e-9
    ]
    if dearer:
        notes.append(f"More expensive routes: {', '.join(dearer)}.")
    fewest = min(r.result.moves for r in solved.values())
    notes.append(
        f"Fewest connections ({fewest}): "
        f"{', '.join(SHORT[k] for k, r in solved.items() if r.result.moves == fewest)}."
    )
    least = min(r.result.nodes_expanded for r in runs.values())
    notes.append(
        f"Fewest nodes expanded ({least}): "
        f"{', '.join(SHORT[k] for k, r in runs.items() if r.result.nodes_expanded == least)}."
    )
    notes.append("These observations describe this problem only, not the algorithms in general.")
    return notes


def render() -> None:
    st.title("Search Algorithm Comparison")
    st.caption("The same problem solved by BFS, DFS, UCS and A*, measured side by side.")
    left, right = st.columns([1, 2.6], gap="medium")
    with left:
        with st.container(border=True):
            try:
                problem = problem_setup("cmp", with_hidden=False, with_algorithm=False)
            except (AIALError, ValueError, KeyError, TypeError) as error:
                st.error(f"Invalid map or request: {error}")
                st.stop()
            unit = st.toggle(
                "Unit step costs (unweighted graph)",
                help="Every connection costs 1: BFS then finds cheapest routes.",
            )
            repeats = st.slider("Timing repetitions", 5, 200, 30, 5)
    graph = problem.graph
    heuristic = problem.heuristic
    if unit:
        graph = graph.with_unit_costs()
        if heuristic == "textbook":
            heuristic = "euclidean"
    with right:
        try:
            runs = compare_algorithms(graph, problem.start, problem.goal, heuristic, repeats)
        except AIALError as error:
            st.error(str(error))
            st.stop()
        st.markdown(
            "\n".join(
                f"- **{MARKDOWN[k]} route:** "
                + (" → ".join(r.result.path) if r.result.found else "no route found")
                for k, r in runs.items()
            )
        )
        st.markdown("**Observations**")
        st.markdown(
            "\n".join(f"- {note.replace('*', chr(92) + '*')}" for note in _observations(runs))
        )

        data = pd.DataFrame(
            {
                "Algorithm": [SHORT[k] for k in runs],
                "Nodes expanded": [r.result.nodes_expanded for r in runs.values()],
                "Route cost": [r.result.cost if r.result.found else 0 for r in runs.values()],
                "Median time (µs)": [round(r.median_microseconds, 1) for r in runs.values()],
                "Peak memory (KiB)": [round(r.peak_memory_kib, 1) for r in runs.values()],
            }
        )
        metrics = ["Nodes expanded", "Route cost", "Median time (µs)", "Peak memory (KiB)"]
        for column, metric in zip([*st.columns(2), *st.columns(2)], metrics):
            column.plotly_chart(
                figures.bar_figure(data, "Algorithm", metric, metric, height=260),
                config=components.PLOTLY_CONFIG,
            )
        st.caption(
            "Time: median of the repetitions on this machine with garbage collection paused. "
            "Memory: peak Python allocation (tracemalloc) during one search. Both are small and "
            "noisy at this scale; nodes expanded is the machine-independent measure."
        )

    st.subheader("Measurements")
    st.dataframe(search_table(runs).drop(columns="Route"), hide_index=True, width="stretch")

    st.subheader("Explored nodes and routes")
    st.caption("Numbers in brackets give the order in which each algorithm expanded the nodes.")
    for row in (ALGORITHMS[:2], ALGORITHMS[2:]):
        for column, name in zip(st.columns(2, gap="medium"), row):
            result = runs[name].result
            figure = figures.graph_figure(
                graph,
                start=problem.start,
                goal=problem.goal,
                explored=result.expanded,
                route=result.path,
                height=400,
                title=ALGORITHM_TITLES[name],
                compact=True,
            )
            column.plotly_chart(figure, config=components.PLOTLY_CONFIG, key=f"cmp_{name}")
    components.legend(figures.GRAPH_LEGEND)

    st.subheader("When is each algorithm appropriate?")
    st.table(
        pd.DataFrame(
            [
                {
                    "Algorithm": t["title"],
                    "Frontier": t["frontier"],
                    "Complete": t["complete"],
                    "Optimal": t["optimal"],
                    "Time": t["time"],
                    "Space": t["space"],
                    "Suitable when": t["use_when"],
                }
                for t in ALGORITHM_THEORY
            ]
        ),
        hide_index=True,
    )

    st.subheader("Every start–destination pair on this map")
    st.markdown(
        "One problem can be lucky for an algorithm. This solves all ordered pairs of locations "
        "and reports how often each algorithm found a cheapest route."
    )
    if st.button("Run all-pairs benchmark"):
        with st.spinner("Searching every pair…"):
            st.session_state.cmp_pairs = (graph.name, summarise_search(benchmark_search(graph)))
    stored = st.session_state.get("cmp_pairs")
    if stored and stored[0] == graph.name:
        st.dataframe(stored[1], hide_index=True, width="stretch")
