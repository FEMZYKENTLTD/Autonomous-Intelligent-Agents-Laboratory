"""Plotly figures for the grid world, location graphs and learning curves."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd
import plotly.graph_objects as go

from aial.agents.model import WorldModel
from aial.core.actions import Position
from aial.environments.graph import LocationGraph, natural_key
from aial.environments.grid import GridLayout
from aial.learning.vacuum_training import TrainingHistory

PRIMARY = "#3D4DB7"
COLORS = {
    "clean": "#E8F5E9",
    "dirt1": "#E6C9A8",
    "dirt2": "#CFA172",
    "dirt3": "#A8744A",
    "obstacle": "#455A64",
    "unknown": "#ECEFF1",
    "unreachable": "#FFE0E0",
    "agent": PRIMARY,
    "visited": "#7986CB",
    "carpet": "#8E24AA",
    "plan": "#EF6C00",
    "wall": "#212121",
    "start": "#2E7D32",
    "goal": "#C62828",
    "current": PRIMARY,
    "explored": "#FFCC80",
    "frontier": "#FFF59D",
    "route": PRIMARY,
    "travelled": "#2E7D32",
    "unvisited": "#FFFFFF",
    "edge": "#B0BEC5",
    "blocked": "#C62828",
}
FONT = dict(family="Source Sans Pro, Segoe UI, Arial, sans-serif", color="#1F2430")

GRID_LEGEND: list[tuple[str, str]] = [
    (COLORS["agent"], "Agent"),
    (COLORS["clean"], "Clean"),
    (COLORS["dirt1"], "Dirty (darker = more dirt)"),
    (COLORS["obstacle"], "Obstacle"),
    (COLORS["wall"], "Wall (thick line)"),
    (COLORS["unknown"], "Unknown"),
    (COLORS["unreachable"], "Unreachable"),
    (COLORS["visited"], "Visited (outline)"),
    (COLORS["carpet"], "Carpet (dotted)"),
    (COLORS["plan"], "Planned route"),
]
GRAPH_LEGEND: list[tuple[str, str]] = [
    (COLORS["start"], "Start"),
    (COLORS["goal"], "Destination"),
    (COLORS["current"], "Current"),
    (COLORS["explored"], "Explored"),
    (COLORS["frontier"], "Frontier"),
    (COLORS["route"], "Route"),
    (COLORS["travelled"], "Travelled"),
    (COLORS["blocked"], "Blocked"),
]


def _dirt_color(level: int) -> str:
    return COLORS[f"dirt{min(3, max(1, level))}"]


def _cell_rect(cell: Position, fill: str, line: str, width: float, dash: str = "solid") -> dict:
    row, col = cell
    pad = 0.47
    return dict(
        type="rect",
        x0=col - pad,
        x1=col + pad,
        y0=row - pad,
        y1=row + pad,
        fillcolor=fill,
        line=dict(color=line, width=width, dash=dash),
        layer="below",
    )


def _wall_segment(cell: Position, neighbour: Position) -> dict:
    (r1, c1), (r2, c2) = cell, neighbour
    if r1 == r2:  # vertical wall between columns
        x = (c1 + c2) / 2
        x0, x1, y0, y1 = x, x, r1 - 0.5, r1 + 0.5
    else:
        y = (r1 + r2) / 2
        x0, x1, y0, y1 = c1 - 0.5, c1 + 0.5, y, y
    return dict(
        type="line", x0=x0, x1=x1, y0=y0, y1=y1, line=dict(color=COLORS["wall"], width=5)
    )


def grid_figure(
    layout: GridLayout,
    *,
    agent: Position | None,
    dirt: dict[Position, int] | None = None,
    model: WorldModel | None = None,
    start: Position | None = None,
    visited: Iterable[Position] = (),
    accessible: Iterable[Position] | None = None,
    plan: Sequence[Position] = (),
    height: int | None = None,
    title: str | None = None,
) -> go.Figure:
    """Draw the building.

    With ``model`` the figure shows what the agent *believes* (unknown rooms stay
    grey); otherwise it shows the true environment given by ``dirt``.
    """
    belief = model is not None
    visited = set(visited)
    accessible = None if accessible is None else set(accessible)
    shapes: list[dict] = []
    hover_x, hover_y, hover_text = [], [], []
    label_x, label_y, label_text = [], [], []
    dirt_x, dirt_y, dirt_text = [], [], []
    mark_x, mark_y, mark_text = [], [], []

    for row in range(layout.rows):
        for col in range(layout.cols):
            cell = (row, col)
            name = layout.label(cell)
            details = [name]
            level = 0
            fill = COLORS["clean"]
            if belief:
                known = model.cells.get(cell)
                if known is None:
                    fill = COLORS["unknown"]
                    mark_x.append(col)
                    mark_y.append(row)
                    mark_text.append("?")
                    details.append("not discovered")
                else:
                    status = model.status(cell)
                    if status == "unknown":
                        fill = COLORS["unknown"]
                        mark_x.append(col)
                        mark_y.append(row)
                        mark_text.append("?")
                        details.append("discovered, not yet checked")
                    elif status == "dirty":
                        level = known.dirt_level or 1
                        fill = _dirt_color(level)
                        details.append(f"believed dirty (level {level})")
                    else:
                        details.append("believed clean")
                    details.append("visited" if known.visits else "not visited")
            elif cell in layout.obstacles:
                fill = COLORS["obstacle"]
                details.append("obstacle")
            else:
                level = (dirt or {}).get(cell, 0)
                fill = _dirt_color(level) if level else COLORS["clean"]
                details.append(f"dirty (level {level})" if level else "clean")
                if cell in layout.carpets:
                    details.append("carpet (2 energy to enter)")
                if accessible is not None and cell not in accessible:
                    fill = COLORS["unreachable"]
                    details.append("unreachable")
                    mark_x.append(col)
                    mark_y.append(row)
                    mark_text.append("✕")
                if cell in visited:
                    details.append("visited")

            line, width = "#FFFFFF", 1.0
            if cell in visited and not belief and cell not in layout.obstacles:
                line, width = COLORS["visited"], 2.5
            shapes.append(_cell_rect(cell, fill, line, width))
            if cell in layout.carpets and not belief:
                carpet = _cell_rect(cell, "rgba(0,0,0,0)", COLORS["carpet"], 1.5, "dot")
                carpet.update(x0=col - 0.36, x1=col + 0.36, y0=row - 0.36, y1=row + 0.36)
                shapes.append(carpet)

            if not (cell in layout.obstacles and not belief):
                label_x.append(col - 0.4)
                label_y.append(row - 0.3)
                label_text.append(name + (" ·S" if cell == start else ""))
            if level:
                dirt_x.append(col)
                dirt_y.append(row + 0.3)
                dirt_text.append("●" * level)
            hover_x.append(col)
            hover_y.append(row)
            hover_text.append(" · ".join(details))

    if belief:
        for position, move in model.blocked:
            target = move.apply(position)
            shapes.append(_wall_segment(position, target))
    else:
        for wall in layout.walls:
            first, second = sorted(wall)
            shapes.append(_wall_segment(first, second))

    figure = go.Figure()
    if len(plan) > 1:
        figure.add_trace(
            go.Scatter(
                x=[c for _, c in plan],
                y=[r for r, _ in plan],
                mode="lines+markers",
                line=dict(color=COLORS["plan"], width=3, dash="dash"),
                marker=dict(size=7, color=COLORS["plan"]),
                hoverinfo="skip",
                showlegend=False,
                name="plan",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=label_x,
            y=label_y,
            text=label_text,
            mode="text",
            textposition="middle right",
            textfont=dict(size=11, color="#546E7A"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=dirt_x,
            y=dirt_y,
            text=dirt_text,
            mode="text",
            textfont=dict(size=11, color="#4E342E"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=mark_x,
            y=mark_y,
            text=mark_text,
            mode="text",
            textfont=dict(size=18, color="#90A4AE"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=hover_x,
            y=hover_y,
            mode="markers",
            marker=dict(size=30, color="rgba(0,0,0,0)"),
            hovertext=hover_text,
            hoverinfo="text",
            showlegend=False,
        )
    )
    if agent is not None:
        figure.add_trace(
            go.Scatter(
                x=[agent[1]],
                y=[agent[0]],
                mode="markers+text",
                marker=dict(size=30, color=COLORS["agent"], line=dict(color="white", width=2)),
                text=["A"],
                textfont=dict(color="white", size=15),
                hovertext=[f"Agent in {layout.label(agent)}"],
                hoverinfo="text",
                showlegend=False,
                name="agent",
            )
        )

    # grids are shown in half-width columns, so size the height to the expected cell width
    size = min(70, max(24, 360 // layout.cols))
    figure.update_layout(
        shapes=shapes,
        height=height or min(520, max(220, layout.rows * size + (60 if title else 24))),
        margin=dict(l=4, r=4, t=36 if title else 4, b=4),
        title=None if title is None else dict(text=title, font=dict(size=15), x=0.01),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        dragmode=False,
    )
    figure.update_xaxes(
        range=[-0.55, layout.cols - 0.45],
        showgrid=False,
        zeroline=False,
        visible=False,
        constrain="domain",
    )
    figure.update_yaxes(
        range=[layout.rows - 0.45, -0.55],
        showgrid=False,
        zeroline=False,
        visible=False,
        scaleanchor="x",
        scaleratio=1,
        constrain="domain",
    )
    return figure


def _edge_trace(
    graph: LocationGraph, pairs: list[tuple[str, str]], name: str, line: dict
) -> go.Scatter:
    xs: list[float | None] = []
    ys: list[float | None] = []
    for u, v in pairs:
        (x0, y0), (x1, y1) = graph.position(u), graph.position(v)
        xs += [x0, x1, None]
        ys += [y0, y1, None]
    return go.Scatter(
        x=xs, y=ys, mode="lines", line=line, name=name, hoverinfo="skip", showlegend=False
    )


def _box(x: float, y: float, width: float, height: float) -> tuple[float, float, float, float]:
    return x - width / 2, y - height / 2, x + width / 2, y + height / 2


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _label_points(graph: LocationGraph) -> dict[tuple[str, str], tuple[float, float]]:
    """Choose where on each edge to write its cost so that it hides as little as possible."""
    positions = [graph.position(n) for n in graph.nodes]
    xs, ys = [p[0] for p in positions], [p[1] for p in positions]
    # approximate pixels per unit; only used to compare label and node-name rectangles
    scale_x = 560 / ((max(xs) - min(xs)) or 1)
    scale_y = 390 / ((max(ys) - min(ys)) or 1)

    taken = []
    for name, (x, y) in zip(graph.nodes, positions):
        taken.append(_box(x * scale_x, y * scale_y, 20, 20))  # marker
        # the name (possibly with an expansion number) is written above the marker
        taken.append(_box(x * scale_x, y * scale_y + 19, 7 * len(name) + 22, 17))

    placed: dict[tuple[str, str], tuple[float, float]] = {}
    for u, v, cost in graph.edges():
        (x0, y0), (x1, y1) = graph.position(u), graph.position(v)
        options = []
        for t in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8):
            point = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            box = _box(point[0] * scale_x, point[1] * scale_y, 7 * len(f"{cost:g}") + 6, 15)
            options.append((sum(_overlap(box, other) for other in taken), point, box))
        _, placed[(u, v)], box = min(options, key=lambda option: option[0])
        taken.append(box)
    return placed


def graph_figure(
    graph: LocationGraph,
    *,
    start: str | None = None,
    goal: str | None = None,
    current: str | None = None,
    explored: Sequence[str] = (),
    frontier: Iterable[str] = (),
    route: Sequence[str] = (),
    travelled: Sequence[str] = (),
    hidden_blocks: Iterable[tuple[str, str]] = (),
    show_costs: bool = True,
    height: int = 460,
    title: str | None = None,
    compact: bool = False,
) -> go.Figure:
    """Draw a location graph with search and navigation state.

    ``explored`` is in expansion order; the order number is shown on each node.
    ``compact`` shrinks markers and labels and omits edge costs, for small multiples.
    """
    figure = go.Figure()
    order = {}
    for index, node in enumerate(explored, start=1):
        order.setdefault(node, index)
    frontier = set(frontier)

    def pair_set(path: Sequence[str]) -> set[frozenset]:
        return {frozenset(p) for p in zip(path, path[1:])}

    route_pairs = pair_set(route)
    travelled_pairs = pair_set(travelled)
    hidden = {frozenset(p) for p in hidden_blocks}
    plain, blocked, hidden_list = [], [], []
    labels_x, labels_y, labels_text, labels_color = [], [], [], []
    label_points = _label_points(graph)
    for u, v, cost in graph.edges():
        key = frozenset((u, v))
        if graph.is_blocked(u, v):
            blocked.append((u, v))
        elif key in hidden:
            hidden_list.append((u, v))
        else:
            plain.append((u, v))
        x, y = label_points[(u, v)]
        labels_x.append(x)
        labels_y.append(y)
        mark = "✕ " if graph.is_blocked(u, v) else ""
        labels_text.append(f"{mark}{cost:g}")
        labels_color.append(COLORS["blocked"] if graph.is_blocked(u, v) else "#607D8B")

    figure.add_trace(_edge_trace(graph, plain, "connections", dict(color=COLORS["edge"], width=2)))
    figure.add_trace(
        _edge_trace(graph, blocked, "blocked", dict(color=COLORS["blocked"], width=2, dash="dash"))
    )
    figure.add_trace(
        _edge_trace(
            graph, hidden_list, "hidden block", dict(color=COLORS["blocked"], width=2, dash="dot")
        )
    )
    if route_pairs:
        figure.add_trace(
            _edge_trace(
                graph,
                [tuple(sorted(p, key=natural_key)) for p in route_pairs],
                "route",
                dict(color=COLORS["route"], width=6),
            )
        )
    if travelled_pairs:
        figure.add_trace(
            _edge_trace(
                graph,
                [tuple(sorted(p, key=natural_key)) for p in travelled_pairs],
                "travelled",
                dict(color=COLORS["travelled"], width=6),
            )
        )
    if show_costs and not compact and len(labels_text) <= 80:
        figure.add_trace(
            go.Scatter(
                x=labels_x,
                y=labels_y,
                text=labels_text,
                mode="markers+text",
                marker=dict(size=16, color="rgba(255,255,255,0.85)"),
                textfont=dict(size=10, color=labels_color),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    def category(node: str) -> str:
        if node in graph.blocked_nodes:
            return "blocked"
        if node == current:
            return "current"
        if node == goal:
            return "goal"
        if node == start:
            return "start"
        if node in route:
            return "route"
        if node in order:
            return "explored"
        if node in frontier:
            return "frontier"
        return "unvisited"

    styles = {
        "unvisited": dict(color=COLORS["unvisited"], size=18, symbol="circle"),
        "frontier": dict(color=COLORS["frontier"], size=20, symbol="circle"),
        "explored": dict(color=COLORS["explored"], size=20, symbol="circle"),
        "route": dict(color="#9FA8DA", size=22, symbol="circle"),
        "start": dict(color=COLORS["start"], size=22, symbol="square"),
        "goal": dict(color=COLORS["goal"], size=26, symbol="star"),
        "current": dict(color=COLORS["current"], size=28, symbol="circle"),
        "blocked": dict(color="#616161", size=20, symbol="x"),
    }
    by_category: dict[str, list[str]] = {}
    for node in graph.nodes:
        by_category.setdefault(category(node), []).append(node)
    small = len(graph) > 25
    for name, style in styles.items():
        nodes = by_category.get(name, [])
        if not nodes:
            continue
        hover = []
        for node in nodes:
            text = f"{node} ({name})"
            if node in order:
                text += f"<br>expanded #{order[node]}"
            hover.append(text)
        figure.add_trace(
            go.Scatter(
                x=[graph.position(n)[0] for n in nodes],
                y=[graph.position(n)[1] for n in nodes],
                mode="markers+text",
                name=name,
                marker=dict(
                    line=dict(color="#37474F", width=1.5),
                    **{**style, "size": style["size"] * (0.75 if compact else 1)},
                ),
                text=[f"{n} ({order[n]})" if n in order and not small else n for n in nodes],
                textposition="top center",
                textfont=dict(size=10 if small or compact else 12),
                cliponaxis=False,
                hovertext=hover,
                hoverinfo="text",
                showlegend=False,
            )
        )
    ys = [graph.position(n)[1] for n in graph.nodes]
    xs = [graph.position(n)[0] for n in graph.nodes]
    pad_x = (max(xs) - min(xs) or 1) * (0.12 if compact else 0.09)
    pad_y = (max(ys) - min(ys) or 1) * 0.1
    figure.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=36 if title else 6, b=6),
        title=None if title is None else dict(text=title, font=dict(size=15), x=0.01),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        dragmode=False,
    )
    figure.update_xaxes(visible=False, range=[min(xs) - pad_x, max(xs) + pad_x])
    figure.update_yaxes(visible=False, range=[min(ys) - pad_y, max(ys) + pad_y])
    return figure


def training_figure(history: TrainingHistory, metric: str, window: int = 50) -> go.Figure:
    """Per-episode training values with a moving average.

    ``metric`` is ``"reward"``, ``"steps"`` or ``"completed"``.
    """
    values = pd.Series([float(getattr(e, metric)) for e in history.episodes])
    episodes = [e.episode for e in history.episodes]
    titles = {
        "reward": "Total reward per training episode",
        "steps": "Actions per training episode",
        "completed": "Training episodes completed (moving share)",
    }
    figure = go.Figure()
    if metric != "completed":
        figure.add_trace(
            go.Scatter(
                x=episodes,
                y=values,
                mode="lines",
                line=dict(color="#C5CAE9", width=1),
                name="per episode",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=episodes,
            y=values.rolling(window, min_periods=1).mean(),
            mode="lines",
            line=dict(color=PRIMARY, width=3),
            name=f"mean of last {window}",
        )
    )
    return _chart_layout(figure, titles[metric], "episode", None)


def evaluation_figure(history: TrainingHistory, metric: str) -> go.Figure:
    """Greedy (no exploration) performance on held-out situations during training."""
    titles = {
        "completion_rate": ("Held-out completion rate", "share of episodes"),
        "mean_steps": ("Held-out mean actions", "actions"),
        "mean_reward": ("Held-out mean reward", "reward"),
        "mean_energy": ("Held-out mean energy", "energy"),
    }
    title, unit = titles[metric]
    figure = go.Figure(
        go.Scatter(
            x=[e.episode for e in history.evaluations],
            y=[getattr(e, metric) for e in history.evaluations],
            mode="lines+markers",
            line=dict(color=PRIMARY, width=3),
            name=title,
        )
    )
    return _chart_layout(figure, title, "training episode", unit, legend=False)


def bar_figure(
    data: pd.DataFrame, x: str, y: str, title: str, color: str = PRIMARY, height: int = 320
) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=data[x],
            y=data[y],
            marker_color=color,
            text=data[y],
            textposition="outside",
            textangle=0,
            constraintext="none",
            cliponaxis=False,
        )
    )
    figure = _chart_layout(figure, title, None, None, height=height, legend=False)
    if len(data) and data[x].astype(str).str.len().max() <= 8:
        figure.update_xaxes(tickangle=0)
    return figure


def box_figure(data: pd.DataFrame, x: str, y: str, title: str, height: int = 340) -> go.Figure:
    figure = go.Figure()
    for name, group in data.groupby(x, sort=False):
        figure.add_trace(go.Box(y=group[y], name=name, marker_color=PRIMARY, boxmean=True))
    return _chart_layout(figure, title, None, None, height=height, legend=False)


def _chart_layout(
    figure: go.Figure,
    title: str,
    x_title: str | None,
    y_title: str | None,
    height: int = 320,
    legend: bool = True,
) -> go.Figure:
    figure.update_layout(
        title=dict(text=title, font=dict(size=15), x=0.01),
        height=height,
        margin=dict(l=10, r=10, t=44, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        showlegend=legend,
        # below the axis title, so it never collides with the chart title
        legend=dict(orientation="h", yanchor="top", y=-0.28, x=0, xanchor="left"),
    )
    figure.update_xaxes(title=x_title, gridcolor="#ECEFF1")
    figure.update_yaxes(title=y_title, gridcolor="#ECEFF1", rangemode="tozero")
    return figure
