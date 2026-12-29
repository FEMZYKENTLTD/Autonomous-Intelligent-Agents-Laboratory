"""Practical Exercise 2: an agent that searches for a destination."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from aial.algorithms.heuristics import HEURISTIC_TITLES, analyse_heuristic, make_heuristic
from aial.algorithms.search import ALGORITHM_TITLES, ALGORITHMS, run_search
from aial.core.exceptions import AIALError
from aial.environments.graph import LocationGraph, natural_key
from aial.environments.maps import DEFAULT_ENDPOINTS, grid_graph, map_preset
from aial.environments.scenarios import preset
from aial.interface import components, figures, state
from aial.navigation.comparison import default_heuristic
from aial.navigation.navigator import DestinationSearchAgent

MAP_CHOICES = {
    "campus": "University campus (metres)",
    "romania": "Romania road map (miles)",
    "teaching": "Teaching graph",
    "grid": "Grid building (from the vacuum layouts)",
    "upload": "Upload a map (JSON)",
}
GRID_BUILDINGS = ("apartment", "office", "maze", "studio")


@dataclass(frozen=True)
class Problem:
    graph: LocationGraph  # includes blockages the agent knows about
    start: str
    goal: str
    algorithm: str
    heuristic: str
    hidden: tuple[tuple[str, str], ...]

    @property
    def signature(self) -> str:
        return json.dumps(
            [self.graph.to_dict(), self.start, self.goal, self.algorithm, self.heuristic]
            + [list(map(list, self.hidden))]
        )


def edge_label(graph: LocationGraph):
    def label(edge: tuple[str, str]) -> str:
        return f"{edge[0]} – {edge[1]} ({graph.edge_cost(*edge):g})"

    return label


def load_map(prefix: str) -> tuple[LocationGraph, str, str, str]:
    """Map selection widgets; returns (graph, default start, default goal, map key)."""
    choice = st.selectbox("Map", list(MAP_CHOICES), format_func=MAP_CHOICES.get, key=f"{prefix}_map")
    if choice == "grid":
        building = st.selectbox(
            "Building",
            GRID_BUILDINGS,
            format_func=lambda k: preset(k).name,
            key=f"{prefix}_building",
        )
        scenario = preset(building)
        graph = grid_graph(scenario.layout, f"Grid: {scenario.name}")
        start = scenario.layout.label(scenario.start)
        goal = max(graph.nodes, key=lambda n: (-graph.position(n)[1], graph.position(n)[0]))
        return graph, start, goal, f"grid-{building}"
    if choice == "upload":
        upload = st.file_uploader("Map file", type="json", key=f"{prefix}_file")
        if upload is None:
            st.info("Upload a map downloaded from this page. Showing the campus until then.")
            choice = "campus"
        else:
            graph = LocationGraph.from_dict(json.loads(upload.getvalue().decode("utf-8")))
            if len(graph) < 1:
                raise AIALError("the uploaded map has no locations")
            return graph, graph.nodes[0], graph.nodes[-1], f"upload-{upload.name}"
    start, goal = DEFAULT_ENDPOINTS[choice]
    return map_preset(choice), start, goal, choice


SHORT_HEURISTICS = {
    "euclidean": "Scaled straight line",
    "manhattan": "Scaled Manhattan",
    "textbook": "Bucharest table",
    "zero": "Zero (same as UCS)",
    "overestimate": "Overestimating",
}


def heuristic_options(graph: LocationGraph, goal: str) -> list[str]:
    options = ["euclidean", "manhattan", "zero", "overestimate"]
    if graph.name == "Romania road map" and goal == "Bucharest":
        options.insert(0, "textbook")
    return options


def problem_setup(prefix: str, with_hidden: bool = True, with_algorithm: bool = True) -> Problem:
    graph, default_start, default_goal, key = load_map(prefix)
    nodes = graph.nodes
    start = st.selectbox(
        "Start", nodes, index=nodes.index(default_start), key=f"{prefix}_start_{key}"
    )
    goal = st.selectbox(
        "Destination", nodes, index=nodes.index(default_goal), key=f"{prefix}_goal_{key}"
    )
    edges = [(u, v) for u, v, _ in graph.edges()]
    with st.expander("Obstacles and blocked paths"):
        blocked = st.multiselect(
            "Blocked connections (known to the agent)",
            edges,
            format_func=edge_label(graph),
            key=f"{prefix}_blocked_{key}",
        )
        closed = st.multiselect("Blocked locations", nodes, key=f"{prefix}_closed_{key}")
        hidden = []
        if with_hidden:
            hidden = st.multiselect(
                "Hidden blockages (discovered on arrival next to them)",
                [e for e in edges if e not in blocked],
                format_func=edge_label(graph),
                key=f"{prefix}_hidden_{key}",
            )
    for u, v in blocked:
        graph.block_edge(u, v)
    for name in closed:
        graph.block_node(name)
    # The comparison page runs all four algorithms, so it has no single algorithm to choose.
    algorithm = "astar"
    if with_algorithm:
        algorithm = st.selectbox(
            "Algorithm",
            ALGORITHMS,
            index=ALGORITHMS.index("astar"),
            format_func=ALGORITHM_TITLES.get,
            key=f"{prefix}_algorithm",
        )
    options = heuristic_options(graph, goal)
    heuristic = default_heuristic(graph, goal)
    if algorithm == "astar" or not with_hidden:
        heuristic = st.selectbox(
            "A* heuristic",
            options,
            index=options.index(heuristic) if heuristic in options else 0,
            format_func=SHORT_HEURISTICS.get,
            key=f"{prefix}_heuristic_{key}_{goal}",
        )
        st.caption(HEURISTIC_TITLES[heuristic])
    return Problem(graph, start, goal, algorithm, heuristic, tuple(hidden))


# -- agent journey ----------------------------------------------------------------------------
def _request_app_rerun() -> None:
    st.session_state.nav_rerun_app = True


def _toggle() -> None:
    st.session_state.nav_running = not st.session_state.nav_running
    st.session_state.nav_last_tick = 0.0
    _request_app_rerun()


def _journey_panel(problem: Problem) -> None:
    if st.session_state.pop("nav_rerun_app", False):
        st.rerun()
    agent: DestinationSearchAgent = st.session_state.nav_agent
    running = st.session_state.nav_running
    if running and not agent.finished:
        now = time.monotonic()
        interval = 1.0 / st.session_state.get("nav_speed", 2)
        if now - st.session_state.get("nav_last_tick", 0.0) >= 0.8 * interval:
            agent.step()
            st.session_state.nav_last_tick = now
    if running and agent.finished:
        st.session_state.nav_running = False
        st.rerun()

    columns = st.columns([1, 1, 1, 1, 2], vertical_alignment="bottom")
    columns[0].button(
        "Pause" if running else ("Resume" if agent.steps else "Start"),
        type="primary",
        on_click=_toggle,
        disabled=agent.finished,
        width="stretch",
        key="nav_toggle",
    )
    columns[1].button(
        "Step", on_click=agent.step, disabled=agent.finished or running, width="stretch", key="nav_step"
    )

    def run_all() -> None:
        agent.run()
        st.session_state.nav_running = False
        _request_app_rerun()

    def reset() -> None:
        agent.reset()
        st.session_state.nav_running = False
        _request_app_rerun()

    columns[2].button("Run to end", on_click=run_all, disabled=agent.finished, width="stretch")
    columns[3].button("Reset", on_click=reset, width="stretch", key="nav_reset")
    columns[4].slider(
        "Speed (moves per second)", 1, 8, 2, key="nav_speed", on_change=_request_app_rerun
    )

    latest = agent.searches[-1] if agent.searches else None
    plan = agent.plan if agent.plan and agent.plan[0] == agent.location else []
    hidden = [e for e in problem.hidden if not agent.belief.is_blocked(*e)]
    figure = figures.graph_figure(
        agent.belief,
        start=agent.start,
        goal=agent.goal,
        current=agent.location,
        explored=latest.expanded if latest else (),
        route=plan,
        travelled=agent.route,
        hidden_blocks=hidden,
    )
    st.plotly_chart(figure, config=components.PLOTLY_CONFIG, key="nav_graph")
    components.legend(figures.GRAPH_LEGEND)

    columns = st.columns(4)
    status = {"arrived": "Arrived", "unreachable": "Unreachable", None: "Travelling"}[agent.status]
    columns[0].metric("Status", status if agent.steps else "Ready")
    columns[1].metric(f"Cost ({agent.belief.units})", f"{agent.cost:g}")
    columns[2].metric("Moves", len(agent.route) - 1)
    columns[3].metric("Searches run", len(agent.searches), help="More than one means replanning.")

    st.subheader("Explanation of the last decision")
    if not agent.steps:
        st.info("Press **Step** or **Start**: every move will be explained here.")
        return
    components.explanation_panel(components.navigation_items(agent.steps[-1]))
    with st.expander(f"Journey log ({len(agent.steps)} decisions)", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Step": s.index,
                        "At": s.location,
                        "Chosen": s.selected,
                        "Replanned": s.replanned,
                        "Cost so far": s.cost_so_far,
                        "Outcome": s.outcome,
                    }
                    for s in agent.steps
                ]
            ),
            hide_index=True,
            width="stretch",
        )


# -- search trace -------------------------------------------------------------------------------
def _trace_tab(problem: Problem) -> None:
    heuristic = make_heuristic(problem.heuristic, problem.graph, problem.goal)
    result = run_search(
        problem.algorithm,
        problem.graph,
        problem.start,
        problem.goal,
        heuristic if problem.algorithm == "astar" else None,
    )
    title = ALGORITHM_TITLES[problem.algorithm]
    (st.success if result.found else st.warning)(f"{title}: {result.message}")
    columns = st.columns(5)
    columns[0].metric("Route cost", f"{result.cost:g}" if result.found else "–")
    columns[1].metric("Moves", result.moves if result.found else "–")
    columns[2].metric("Nodes expanded", result.nodes_expanded)
    columns[3].metric("Nodes generated", result.generated)
    columns[4].metric("Largest frontier", result.max_frontier)
    if problem.hidden:
        st.caption("Hidden blockages are not on the agent's map, so this search ignores them.")

    total = len(result.trace)
    position = 0
    if total:
        position = st.slider(
            "Step through the search",
            0,
            total,
            total,
            key=f"trace_{problem.signature.__hash__()}",
        )
    step = result.trace[position - 1] if position else None
    figure = figures.graph_figure(
        problem.graph,
        start=problem.start,
        goal=problem.goal,
        current=step.node if step and position < total else None,
        explored=step.explored if step else (),
        frontier=[n for n, _ in step.frontier] if step else (),
        route=result.path if position == total else (),
    )
    st.plotly_chart(figure, config=components.PLOTLY_CONFIG, key="trace_graph")
    components.legend(figures.GRAPH_LEGEND)
    if step:
        kind = problem.algorithm
        detail = {
            "bfs": f"depth {step.g:g}",
            "dfs": f"depth {step.g:g}",
            "ucs": f"g = {step.g:g}",
            "astar": f"g = {step.g:g}, h = {step.h:.1f}, f = {step.g + step.h:.1f}",
        }[kind]
        st.markdown(
            f"**Step {step.number}:** removed **{step.node}** from the frontier ({detail}). "
            f"Added: {', '.join(step.added) or 'nothing'}."
            # note is "goal generated" (BFS) or "goal selected" (DFS, UCS, A*)
            + (f" The goal was {step.note.split()[-1]}, so the search stops." if step.note else "")
        )
    if total:
        priority = {"bfs": "depth", "dfs": "depth", "ucs": "g", "astar": "f"}[problem.algorithm]
        table = pd.DataFrame(
            [
                {
                    "Step": s.number,
                    "Node": s.node,
                    "g": round(s.g, 2),
                    **(
                        {"h": round(s.h, 2), "f": round(s.g + s.h, 2)}
                        if problem.algorithm == "astar"
                        else {}
                    ),
                    "Added": ", ".join(s.added),
                    f"Frontier (next first, {priority})": ", ".join(
                        f"{n} ({p:.4g})" for n, p in s.frontier
                    ),
                }
                for s in result.trace
            ]
        )
        if problem.algorithm in ("bfs", "dfs"):
            table = table.rename(columns={"g": "Depth"})
        with st.expander("Full search trace"):
            st.dataframe(table, hide_index=True, width="stretch")


# -- heuristic check -------------------------------------------------------------------------------
def _heuristic_tab(problem: Problem) -> None:
    st.markdown(
        "A heuristic **h(n)** estimates the remaining cost to the destination. It is *admissible* "
        "if it never overestimates the true cheapest cost h\\*(n) and *consistent* if "
        "h(u) ≤ cost(u,v) + h(v) for every connection. Both are checked exactly below "
        "(true costs from Dijkstra's algorithm via NetworkX)."
    )
    rows = []
    for name in heuristic_options(problem.graph, problem.goal):
        h = make_heuristic(name, problem.graph, problem.goal)
        report = analyse_heuristic(problem.graph, problem.goal, h)
        search = run_search(
            "astar", problem.graph, problem.start, problem.goal, h, record_trace=False
        )
        rows.append(
            {
                "Heuristic": HEURISTIC_TITLES[name],
                "Admissible": report.admissible,
                "Consistent": report.consistent,
                "A* route cost": search.cost if search.found else None,
                "A* nodes expanded": search.nodes_expanded,
                "Verdict": report.verdict,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    h = make_heuristic(problem.heuristic, problem.graph, problem.goal)
    values = []
    for node in sorted(problem.graph.nodes, key=natural_key):
        true = run_search("ucs", problem.graph, node, problem.goal, record_trace=False)
        values.append(
            {
                "Location": node,
                "h(n)": round(h(node), 2),
                "True cost h*(n)": true.cost if true.found else None,
                "Overestimates": bool(true.found and h(node) > true.cost + 1e-9),
            }
        )
    st.markdown(f"**{HEURISTIC_TITLES[problem.heuristic]}** towards {problem.goal}")
    st.dataframe(pd.DataFrame(values), hide_index=True, width="stretch", height=320)


def render() -> None:
    st.title("Destination Search")
    st.caption(
        "Practical Exercise 2 — an agent that searches for a destination in a small environment: it "
        "plans a route on its map, moves, senses blocked connections and replans."
    )
    state.get("nav_running", False)
    left, right = st.columns([1, 2.6], gap="medium")
    with left:
        with st.container(border=True):
            try:
                problem = problem_setup("nav")
                if st.session_state.get("nav_signature") != problem.signature:
                    st.session_state.nav_agent = DestinationSearchAgent(
                        problem.graph,
                        problem.start,
                        problem.goal,
                        problem.algorithm,
                        problem.heuristic,
                        problem.hidden,
                    )
                    st.session_state.nav_signature = problem.signature
                    st.session_state.nav_running = False
            except (AIALError, ValueError, KeyError, TypeError) as error:
                st.error(f"Invalid map or request: {error}")
                st.stop()
            st.download_button(
                "Download this map (JSON)",
                json.dumps(problem.graph.to_dict(), indent=2),
                "aial_map.json",
                "application/json",
            )
    with right:
        journey, trace, heuristic = st.tabs(["Agent journey", "Search trace", "Heuristic check"])
        with journey:
            interval = None
            if st.session_state.nav_running:
                interval = 1.0 / st.session_state.get("nav_speed", 2)
            st.fragment(_journey_panel, run_every=interval)(problem)
        with trace:
            _trace_tab(problem)
        with heuristic:
            _heuristic_tab(problem)
