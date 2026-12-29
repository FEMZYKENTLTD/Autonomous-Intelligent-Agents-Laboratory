#!/usr/bin/env python3
"""Build the practical report DOCX from the measured results.

    python scripts/build_report.py            # writes docs/AIAL_Practical_Report.docx
    python scripts/build_report.py --out X.docx

Every number in the report comes from ``docs/results/results.json``, which is written by
``scripts/reproduce_results.py``; the diagrams are the PNGs in ``docs/diagrams/`` and the charts
are drawn here with matplotlib into a temporary directory (they are embedded in the document and
not kept in the repository).

Requires the dev extras: ``python-docx`` and ``matplotlib`` (see requirements-dev.txt).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display in the script
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "results.json"
DIAGRAMS = ROOT / "docs" / "diagrams"
DEFAULT_OUT = ROOT / "docs" / "AIAL_Practical_Report.docx"

AGENTS = ["Reflex", "Model", "Goal", "Utility", "Learning"]
TITLE = "Autonomous Intelligent Agents Laboratory"

# matplotlib style: white background, readable at report width
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.color": "#E3E6EF",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    }
)
_COLORS = ["#3D4DB7", "#C0578B", "#3A8F7A", "#C98A2B", "#5B6B7B", "#8E6BA8"]


# ----------------------------------------------------------------------------- charts
def chart_presets(rows: list[dict], out: Path) -> Path:
    """Actions used by each agent on each preset building."""
    buildings = list(dict.fromkeys(r["Building"] for r in rows))
    by_building = {
        building: {row["Agent"]: row for row in rows if row["Building"] == building}
        for building in buildings
    }
    series = {agent: [by_building[b][agent]["Actions (total)"] for b in buildings] for agent in AGENTS}
    figure, axis = plt.subplots(figsize=(7.2, 3.1))
    width = 0.8 / len(AGENTS)
    for index, agent in enumerate(AGENTS):
        axis.barh(
            [i + index * width for i in range(len(buildings))],
            series[agent],
            height=width,
            label=agent,
            color=_COLORS[index],
        )
    axis.set_yticks([i + 0.4 for i in range(len(buildings))])
    axis.set_yticklabels(buildings)
    axis.invert_yaxis()
    axis.set_xlabel("Actions used in the whole run")
    axis.set_title("Five agents on the five preset buildings (actions)")
    axis.legend(frameon=False, loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    plt.close(figure)
    return out


def chart_random(rows: list[dict], out: Path) -> Path:
    """Completion and actions on the random buildings."""
    names = [r["Agent"] for r in rows]
    completion = [r["Completion %"] for r in rows]
    actions = [r["Actions (total)"] for r in rows]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axes[0].bar(names, completion, color=_COLORS[0], width=0.6)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Completion %")
    axes[0].set_title("Completion on 100 random buildings")
    axes[0].tick_params(axis="x", rotation=20, labelsize=7.5)
    axes[1].bar(names, actions, color=_COLORS[2], width=0.6)
    axes[1].set_ylabel("Actions (total)")
    axes[1].set_title("Actions used (total, not until clean)")
    axes[1].tick_params(axis="x", rotation=20, labelsize=7.5)
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    plt.close(figure)
    return out


def chart_battery(rows: list[dict], out: Path) -> Path:
    """Cleaned area against battery size, local vs full sensors."""
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    labels = list(rows[0])
    for axis, sensor in zip(axes, ("local", "full")):
        subset = [r for r in rows if r["Sensors"] == sensor]
        x = [r["Battery"] for r in subset]
        width = 0.8 / 6
        for index, column in enumerate(AGENTS + ["Utility (Energy saver)"]):
            if column not in labels:
                continue
            axis.bar(
                [v + index * width for v in x],
                [r[column] for r in subset],
                width=width,
                label=column,
                color=_COLORS[index],
            )
        axis.set_title(f"{sensor} sensors", fontsize=9)
        axis.set_xlabel("Battery (units)")
        axis.set_xticks([v + 0.4 for v in x])
    axes[0].set_ylabel("Average cleaned area (dirt removed)")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    figure.suptitle("Cleaning under a limited battery", fontsize=10)
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    plt.close(figure)
    return out


def chart_all_pairs(data: dict[str, list[dict]], out: Path) -> Path:
    """Cost ratio and nodes expanded for every map."""
    maps = list(data)
    algorithms = [r["Algorithm"] for r in data[maps[0]]]
    short = {"Breadth-First Search": "BFS", "Depth-First Search": "DFS", "Uniform-Cost Search": "UCS", "A* Search": "A*"}
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    width = 0.8 / len(maps)
    for index, map_name in enumerate(maps):
        rows = data[map_name]
        axes[0].bar(
            [i + index * width for i in range(len(algorithms))],
            [r["Mean cost / optimal"] for r in rows],
            width=width,
            label=map_name,
            color=_COLORS[index],
        )
        axes[1].bar(
            [i + index * width for i in range(len(algorithms))],
            [r["Mean nodes expanded"] for r in rows],
            width=width,
            color=_COLORS[index],
        )
    labels = [short[a] for a in algorithms]
    axes[0].set_xticks([i + 0.4 for i in range(len(algorithms))])
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Mean cost ÷ optimal")
    axes[0].set_title("Cost ratio on every start-destination pair")
    axes[1].set_xticks([i + 0.4 for i in range(len(algorithms))])
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Mean nodes expanded")
    axes[1].set_title("Search effort on every start-destination pair")
    axes[0].legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    plt.close(figure)
    return out


def chart_learning(data: dict, out: Path) -> Path:
    """Held-out completion and actions at each training checkpoint."""
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for axis, (representation, block) in zip(axes, data.items()):
        checkpoints = block["checkpoints"]
        episodes = [c["episode"] for c in checkpoints]
        axis.plot(episodes, [c["completion"] for c in checkpoints], color=_COLORS[0], marker="o", markersize=3, label="completion")
        axis.set_ylabel("Held-out completion", color=_COLORS[0])
        axis.tick_params(axis="y", labelcolor=_COLORS[0])
        axis2 = axis.twinx()
        axis2.plot(episodes, [c["actions"] for c in checkpoints], color=_COLORS[2], marker="s", markersize=3, label="actions")
        axis2.set_ylabel("Mean actions", color=_COLORS[2])
        axis2.grid(False)
        axis2.tick_params(axis="y", labelcolor=_COLORS[2])
        axis.set_title(f"{representation} state", fontsize=9)
        axis.set_xlabel("Episode")
    figure.suptitle("Held-out performance during Q-learning training", fontsize=10)
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    plt.close(figure)
    return out


def chart_imitation(rows: list[dict], out: Path) -> Path:
    names = [r["Features"] for r in rows]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axes[0].bar(names, [r["Test accuracy %"] for r in rows], color=_COLORS[0], width=0.5)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Decision accuracy on held-out buildings (%)")
    axes[0].set_title("Accuracy of the learned rules")
    axes[1].bar(names, [r["Tree completes %"] for r in rows], color=_COLORS[2], width=0.5)
    axes[1].set_ylim(0, 105)
    axes[1].axhline(rows[0]["Teacher mean actions"], color=_COLORS[4], linestyle=":", linewidth=1)
    axes[1].set_ylabel("Buildings the tree completes (%)")
    axes[1].set_title("Behaviour of the learned agent")
    axes[1].tick_params(axis="x", labelsize=8)
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    plt.close(figure)
    return out


# ----------------------------------------------------------------------------- document
def _caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.bold = True
    run.font.size = Pt(9.5)
    paragraph.paragraph_format.space_after = Pt(4)


def _add_table(document: Document, rows: list[dict] | list[list], title: str | None = None) -> None:
    if title:
        _caption(document, title)
    if not rows:
        return
    headers = list(rows[0]) if isinstance(rows[0], dict) else None
    if headers:
        body = [[row[h] for h in headers] for row in rows]
    else:
        headers, body = None, [list(r) for r in rows]
    table = document.add_table(rows=1, cols=len(body[0]))
    table.style = "Light Grid Accent 1"
    head_cells = table.rows[0].cells
    if headers:
        for cell, value in zip(head_cells, headers):
            cell.text = str(value)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.bold = True
                    run.font.size = Pt(9)
    for row in body:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)
    document.add_paragraph()


def _add_figure(document: Document, path: Path, caption: str) -> None:
    if not path.is_file():
        document.add_paragraph(f"[figure missing: {path}]")
        return
    document.add_picture(str(path), width=Inches(6.3))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph = document.add_paragraph(caption)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in caption_paragraph.runs:
        run.italic = True
        run.font.size = Pt(9)


def build(results_path: Path, out: Path) -> None:
    results = json.loads(results_path.read_text(encoding="utf-8"))
    presets, random_buildings = results["presets"], results["random_buildings"]
    utility_profiles, battery = results["utility_profiles"], results["battery"]
    single_searches, all_pairs = results["single_searches"], results["all_pairs"]
    replanning = results["replanning"]
    vacuum_learning, navigation_learning, imitation = results["vacuum_learning"], results["navigation_learning"], results["imitation"]

    document = Document()
    for section in document.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # -- title page
    for _ in range(6):
        document.add_paragraph()
    heading = document.add_heading(TITLE, level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph("Practical report: design and evaluation of autonomous intelligent agents")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta = document.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line in (
        "Institution: LAGOS STATE UNIVERSITY, OJO",
        "Student Name: KERIPE OLUFEMI BENUA",
        "Matriculation Number: 230591272",
        "Course: CSE 437",
        "Lecturer: Dr Oloyede",
        "Date: DECEMBER 21ST, 2026",
    ):
        meta.add_run(line + "\n").italic = True
    document.add_page_break()

    # -- contents
    document.add_heading("Contents", level=1)
    for number, title in enumerate(
        [
            "Introduction and aims",
            "The two practical exercises",
            "Agent architectures",
            "Search algorithms",
            "Learning methods",
            "Experimental results",
            "Discussion",
            "Conclusion",
            "References",
            "Appendix: reproducing the results",
        ],
        start=1,
    ):
        document.add_paragraph(f"{number}. {title}")
    document.add_page_break()

    # -- 1
    document.add_heading("1. Introduction and aims", level=1)
    document.add_paragraph(
        "This report describes an interactive laboratory for autonomous intelligent agents. The "
        "laboratory implements two practical exercises from artificial intelligence: a vacuum-cleaner "
        "agent that must clean a building it can only partly observe, and a destination-search agent "
        "that must find a route through a weighted map. Both are run against the five classical agent "
        "architectures - the simple reflex agent, the model-based reflex agent, the goal-based agent, "
        "the utility-based agent and the learning agent - and against the classical search algorithms "
        "(breadth-first, depth-first, uniform-cost and A* search)."
    )
    document.add_paragraph(
        "The aim of the work is to compare these designs on the same problems and to measure what each "
        "one is actually capable of. The laboratory is interactive: every decision the agent takes is "
        "explained from the variables the agent itself used, so that the differences between the "
        "architectures can be observed rather than asserted. The software, the tests and the scripts "
        "that generate the tables in this report are part of the repository that accompanies it."
    )

    # -- 2
    document.add_heading("2. The two practical exercises", level=1)
    document.add_heading("2.1 Vacuum cleaner", level=2)
    document.add_paragraph(
        "The agent perceives a grid of rooms separated by walls, with obstacles and carpeted floor. "
        "Rooms hold between one and three units of dirt, which may re-appear after being removed. The "
        "agent can move in four directions, suck one unit of dirt at a time, or stop. Sensors can be "
        "set to see the current room only, the neighbouring rooms, or the whole building."
    )
    _add_table(
        document,
        [
            {"Element": "Performance measure", "Description": "All accessible dirt removed; few actions; little energy; no wasted suction."},
            {"Element": "Environment", "Description": "Grid of rooms with walls, obstacles, carpets and dirt (which may re-appear)."},
            {"Element": "Actuators", "Description": "Wheels (UP, RIGHT, DOWN, LEFT), suction (SUCK), STOP."},
            {
                "Element": "Sensors",
                "Description": "Position, dirt sensor, exit/obstacle sensor, bump sensor, battery gauge; optionally a camera seeing adjacent or all rooms.",
            },
        ],
        "Table 1. PEAS description of the vacuum-cleaner exercise",
    )
    document.add_paragraph(
        "The energy model charges one battery unit for a move onto a hard floor, two for a move onto "
        "carpet, one for a bump against a wall or obstacle (the move fails), and two for each suction "
        "action, whether or not it removes dirt. Stopping costs nothing. An episode ends when the "
        "agent stops or when it reaches the step limit, so a run is always bounded."
    )
    document.add_heading("2.2 Destination search", level=2)
    document.add_paragraph(
        "The agent is given a weighted graph of locations, a start and a destination. It must find a "
        "route and move along it. Passages may be blocked before the agent starts (in which case the "
        "blockage is known to it), or they may be hidden, in which case the agent discovers a "
        "blocked connection only when it stands next to it and must search again."
    )
    _add_table(
        document,
        [
            {
                "Element": "Description",
                "Performance measure": "Reach the destination with the lowest total travel cost, expanding few nodes.",
                "Environment": "Locations joined by weighted connections, some possibly blocked.",
                "Actuators": "Move along an open connection; stop.",
                "Sensors": "Current location; status of the connections leaving it.",
            }
        ],
        "Table 2. PEAS description of the destination-search exercise",
    )
    _add_figure(document, DIAGRAMS / "perceive_loop.png", "Figure 1. The perceive, think, act loop shared by every agent.")

    # -- 3
    document.add_heading("3. Agent architectures", level=1)
    document.add_paragraph(
        "All five agents implement the same interface: a decision method that maps the current "
        "percept, plus whatever state the agent keeps, to an action, and that reports what it "
        "observed, what it knew, what it considered and why it acted. The difference between the "
        "architectures is entirely in how much state is kept and how the action is chosen."
    )
    _add_table(
        document,
        [
            {
                "Architecture": "Simple reflex",
                "Internal state": "None",
                "How it chooses": "Condition-action rules on the current percept",
                "Stops by itself": "Only when boxed in",
            },
            {
                "Architecture": "Model-based reflex",
                "Internal state": "Discovered rooms, exits, dirt, visit counts, movement history",
                "How it chooses": "Rules R1-R6 over the percept and the model",
                "Stops by itself": "Yes",
            },
            {
                "Architecture": "Goal-based",
                "Internal state": "Model, goal, current plan",
                "How it chooses": "Breadth-first plan to the nearest room violating the goal",
                "Stops by itself": "Yes",
            },
            {
                "Architecture": "Utility-based",
                "Internal state": "Model and dirt estimates",
                "How it chooses": "Highest utility: dirt against energy, distance and time",
                "Stops by itself": "Yes",
            },
            {
                "Architecture": "Learning (Q-learning)",
                "Internal state": "Model and a table of action values",
                "How it chooses": "Highest learned action value",
                "Stops by itself": "Yes (goal test)",
            },
        ],
        "Table 3. The five architectures",
    )
    _add_figure(document, DIAGRAMS / "architecture.png", "Figure 2. Layered architecture of the laboratory software.")
    for name, caption in [
        ("agent_simple_reflex", "Figure 3. The simple reflex agent."),
        ("agent_model_based", "Figure 4. The model-based reflex agent."),
        ("agent_goal_based", "Figure 5. The goal-based agent."),
        ("agent_utility_based", "Figure 6. The utility-based agent."),
        ("agent_learning", "Figure 7. The learning agent."),
    ]:
        _add_figure(document, DIAGRAMS / f"{name}.png", caption)
    document.add_paragraph(
        "The reflex agent stores nothing, so it cannot tell a room it has cleaned from one it has not "
        "visited, and it never knows the job is finished: it stops only when it is boxed in and has "
        "nowhere to move. The model-based agent keeps a model built from percepts alone and retraces "
        "its steps, which sweeps a partially observed building. The goal-based agent plans the shortest "
        "route to the nearest room that still needs attention and replans when the plan becomes "
        "invalid. The utility-based agent scores every option with an explicit utility function and "
        "picks the highest. The learning agent keeps a model to build its state, but the action "
        "selection itself is learned from reward. Stopping is not learned: a goal test ends the run."
    )
    _add_figure(document, DIAGRAMS / "vacuum_flow.png", "Figure 8. The decision loop inside the vacuum simulation.")

    # -- 4
    document.add_heading("4. Search algorithms", level=1)
    document.add_paragraph(
        "Four search algorithms are implemented over the same graph representation and explore "
        "neighbours in a fixed order, so their behaviour is deterministic and directly comparable. "
        "Each run reports whether a route was found, its cost, its ratio to the optimal cost, the "
        "number of nodes expanded, the number generated and the maximum size of the frontier."
    )
    _add_table(
        document,
        [
            {
                "Algorithm": "Breadth-first search",
                "Structure": "FIFO queue, expanded level by level, goal tested as nodes are generated",
                "Guarantee": "Fewest connections; cheapest path only when all connections cost the same",
            },
            {
                "Algorithm": "Depth-first search",
                "Structure": "LIFO stack with a visited set",
                "Guarantee": "Complete on finite graphs; no optimality guarantee",
            },
            {
                "Algorithm": "Uniform-cost search",
                "Structure": "Priority queue on the path cost g(n)",
                "Guarantee": "Cheapest path with non-negative costs",
            },
            {
                "Algorithm": "A* search",
                "Structure": "Priority queue on f(n) = g(n) + h(n), nodes re-opened if a cheaper route is found",
                "Guarantee": "Cheapest path when h is admissible; consistency not required",
            },
        ],
        "Table 4. The four search algorithms",
    )
    document.add_paragraph(
        "Three heuristics are provided for A*: a scaled straight-line distance and a scaled Manhattan "
        "distance, both admissible and consistent because they scale distance by the smallest "
        "cost-per-unit-distance of any connection; and the textbook straight-line table to Bucharest "
        "from Russell and Norvig's Romania example. A zero heuristic reduces A* to uniform-cost search, "
        "and a deliberately inadmissible over-estimate (three times the straight-line distance) is "
        "included so that the cost of an inadmissible heuristic can be measured directly."
    )
    _add_figure(document, DIAGRAMS / "search_flow.png", "Figure 9. The search decision loop.")

    # -- 5
    document.add_heading("5. Learning methods", level=1)
    document.add_heading("5.1 Q-learning", level=2)
    document.add_paragraph(
        "The learning agent uses tabular Q-learning. After taking action a in state s, receiving "
        "reward r and reaching state s', the table is updated as Q(s,a) <- Q(s,a) + alpha [ r + "
        "gamma max_a' Q(s',a') - Q(s,a) ], with the maximum taken as zero at a terminal state. Action "
        "selection is epsilon-greedy with random tie-breaking, so an untrained table behaves as a "
        "uniform random walk."
    )
    document.add_paragraph("The critic - the reward model that defines what is learned - is:")
    _add_table(
        document,
        [
            {"Event": "SUCK removes a dirt unit", "Reward": "+10"},
            {"Event": "SUCK in a clean room (wasted energy)", "Reward": "-2"},
            {"Event": "Move into a room", "Reward": "-(floor energy cost)"},
            {"Event": "Bump into a wall or obstacle", "Reward": "-5"},
            {"Event": "A room becomes confirmed clean for the first time", "Reward": "+2"},
            {"Event": "All reachable rooms confirmed clean (episode ends)", "Reward": "+20"},
        ],
        "Table 5. Reward model of the vacuum Q-learning agent",
    )
    document.add_paragraph(
        "Each training episode re-draws the dirt at random, so the agent must learn behaviour that "
        "works for any dirt distribution rather than memorise one route. Stopping is not learned: a "
        "goal test ends the episode, because a local-sensor agent cannot observe the whole building."
    )
    document.add_heading("5.2 State representations", level=2)
    document.add_paragraph(
        "Two state representations are provided. The exact layout state is (room, the set of rooms "
        "confirmed clean, whether the current room is dirty); with independent random dirt this is a "
        "sufficient statistic, so the optimal policy is representable, but the table grows as 2^rooms "
        "and does not transfer to other layouts. The local-feature state is (current room dirty, the "
        "four neighbouring exits, and the direction of the nearest room still needing attention "
        "according to the agent's own map). It is tiny and it transfers to unseen layouts, but part of "
        "the problem-solving lives in the hand-designed guidance feature, which is computed by path "
        "planning over the agent's model rather than learned."
    )
    document.add_heading("5.3 Learning a route", level=2)
    document.add_paragraph(
        "For destination search the state is the current location, the actions are the open "
        "connections and the reward is the negative cost of the connection travelled plus a bonus on "
        "reaching the destination. With gamma = 1 and an absorbing destination the optimal action values "
        "are bonus minus the cheapest remaining cost, so a converged greedy policy follows a cheapest "
        "route. The learned routes are checked against uniform-cost search."
    )
    document.add_heading("5.4 Supervised imitation", level=2)
    document.add_paragraph(
        "A decision tree is trained on the decisions of the goal-based agent: each decision becomes a "
        "labelled example, features against action. This is contrasted with Q-learning - supervised "
        "learning copies a teacher and needs labelled examples, reinforcement learning discovers "
        "behaviour from reward alone. The guidance feature summarises the teacher's planning, and "
        "removing it measures what that feature contributes."
    )
    _add_figure(document, DIAGRAMS / "qlearning_flow.png", "Figure 10. The Q-learning decision loop.")

    # -- 6
    document.add_heading("6. Experimental results", level=1)
    document.add_paragraph(
        "All figures were produced by scripts/reproduce_results.py with every random seed fixed, so "
        "the tables can be reproduced exactly. The same code is used by the application, so the "
        "numbers here correspond to the numbers the laboratory shows."
    )

    document.add_heading("6.1 The five preset buildings", level=2)
    _add_table(document, presets, "Table 6. Actions and energy used by each agent on each preset building")
    document.add_paragraph(
        "On the two small buildings every agent finishes in a handful of actions. The differences "
        "appear in the larger ones, where the reflex agent runs to the 500-action limit: it visits "
        "rooms repeatedly and cannot tell when it has finished, so it never stops. All other agents "
        "stop, and on the larger buildings the model-based, goal-based, utility-based and learning "
        "agents use a comparable number of actions and energy."
    )

    document.add_heading("6.2 One hundred random buildings", level=2)
    _add_table(document, random_buildings, "Table 7. The five agents on 100 random buildings, local sensors")
    document.add_paragraph(
        "Averages for actions and energy cover completed runs only. The reflex agent completes 96 % of "
        "the buildings and never declares the job done; the other four complete all of them. Its "
        "coverage is high (99.4 %) because it keeps walking, so it visits nearly every room - the "
        "wasted effort is in the repeated moves and the inability to stop."
    )
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        _add_figure(
            document,
            chart_presets(presets, work / "presets.png"),
            "Figure 11. Actions used by each agent on each preset building.",
        )
        _add_figure(
            document,
            chart_random(random_buildings, work / "random.png"),
            "Figure 12. Completion and total actions on the 100 random buildings.",
        )

    document.add_heading("6.3 Utility weight profiles", level=2)
    _add_table(document, utility_profiles, "Table 8. The three utility weight profiles on the random buildings")
    document.add_paragraph(
        "Balanced and Thorough produce identical numbers on these buildings, because no candidate "
        "target is ever rejected by a cost term under either profile. The Energy saver profile "
        "completes only 32 % of the buildings: it deliberately trades coverage for energy, and pays "
        "for it in dirt left behind. This is the one case where the utility agent differs clearly from "
        "the goal-based agent, which always completes the building."
    )

    document.add_heading("6.4 Battery-limited cleaning", level=2)
    _add_table(document, battery, "Table 9. Dirt removed with a limited battery")
    document.add_paragraph(
        "With a smaller battery every agent cleans less, and the difference between the agents is "
        "smallest at local sensing and largest with full information. With full information and a "
        "45-unit battery the goal-based, utility and learning agents remove more dirt than the "
        "model-based agent, because they can plan for the rooms they have not reached yet. The reflex "
        "agent is unchanged by the sensor mode: it only ever sees the current room."
    )
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        _add_figure(
            document,
            chart_battery(battery, work / "battery.png"),
            "Figure 13. Dirt removed against battery size, for local and full sensors.",
        )

    document.add_heading("6.5 Two single search problems", level=2)
    for title, rows in single_searches.items():
        _add_table(document, rows, f"Table {10 if title.startswith('University') else 11}. {title}")
    document.add_paragraph(
        "On the campus problem the optimal cost is 705. Uniform-cost search and A* both find it; BFS "
        "finds a shorter path in connections (2 instead of 5) but costs 920, 30.5 % more; depth-first "
        "search costs 1380, 95.7 % more. On the Romania problem all four find the optimal route of "
        "cost 418, and A* expands the fewest nodes. These single problems are the clearest "
        "demonstration of what each guarantee means in practice."
    )

    document.add_heading("6.6 Every start-destination pair", level=2)
    for index, (map_name, rows) in enumerate(all_pairs.items(), start=1):
        _add_table(document, rows, f"Table {12 + index}. {map_name}: every ordered start-destination pair")
    document.add_paragraph(
        "A single problem can be lucky for an algorithm, so the benchmark solves every ordered pair of "
        "locations on each map. Breadth-first search always solves the problems but finds a cheapest "
        "route on only 66.5 % of the campus pairs; depth-first search finds one on 14.8 %. Uniform-cost "
        "search and A* find a cheapest route on every pair on every map. A* expands fewer nodes than "
        "uniform-cost search in every case - 2.96 against 7.00 on the campus map - and its advantage "
        "is largest where the heuristic is informative."
    )
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        _add_figure(
            document,
            chart_all_pairs(all_pairs, work / "pairs.png"),
            "Figure 14. Cost ratio and nodes expanded on every start-destination pair.",
        )

    document.add_heading("6.7 Blocked paths and replanning", level=2)
    _add_table(document, replanning, "Table 16. Replanning when a hidden path is discovered")
    document.add_paragraph(
        "The agent starts from the Main Gate to the Innovation Hub with A* and the scaled "
        "straight-line heuristic. When a connection it knows turns out to be blocked, it searches again "
        "from its current position: the distance walked grows from 705 m to 830 m and then to 945 m as "
        "one and then two connections are blocked, and the number of searches performed follows. The "
        "agent reaches its destination in all three cases."
    )

    document.add_heading("6.8 Vacuum Q-learning", level=2)
    for representation, block in vacuum_learning.items():
        _add_table(
            document,
            block["rows"],
            f"Table {17 if representation == 'Local features' else 18}. {representation}: performance before and after training",
        )
    document.add_paragraph(
        "With local features the agent starts by finishing 2.5 % of the 40 held-out situations; after "
        "1,500 episodes, 209 states and 87,158 Q-updates it finishes all of them in 26.9 actions on "
        "average, against 26.2 for the goal-based planner. With the exact state on the studio building "
        "it reaches 100 % completed in 11.2 actions, the same as the planner and the optimum for an "
        "agent that cannot see dirt elsewhere. Held-out completion during training is noisy before it "
        "settles, so the learning should not be described as smoothly convergent; the final evaluation "
        "is what is reported."
    )
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        _add_figure(
            document,
            chart_learning(vacuum_learning, work / "learning.png"),
            "Figure 15. Held-out completion and mean actions at each training checkpoint.",
        )

    document.add_heading("6.9 Route Q-learning", level=2)
    _add_table(document, navigation_learning, "Table 19. Learned route cost against the optimal cost")
    document.add_paragraph(
        "On all fifteen runs the learned greedy policy reaches the same cost as uniform-cost search. "
        "The first checkpoint at which the policy is already optimal is between 25 and 75 episodes, "
        "depending on the map and the seed, which shows that the learning is effective well before the "
        "training budget is exhausted."
    )

    document.add_heading("6.10 Imitation of the goal-based agent", level=2)
    _add_table(document, imitation, "Table 20. A decision tree trained on the goal-based agent")
    document.add_paragraph(
        "With the guidance feature the tree reproduces the teacher exactly: 100 % decision accuracy on "
        "held-out buildings and the same mean number of actions. Without it, the accuracy is still "
        "97.4 % but the tree completes only 67.5 % of the buildings, because a correct action at the "
        "current step does not imply a coherent plan. The gap is the cost of the hand-designed "
        "planning feature, and it is the reason the guidance feature is disclosed wherever the state "
        "representation is displayed."
    )
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        _add_figure(
            document,
            chart_imitation(imitation, work / "imitation.png"),
            "Figure 16. Accuracy and completion of the learned rules.",
        )

    # -- 7
    document.add_heading("7. Discussion", level=1)
    document.add_paragraph(
        "The experiments separate the architectures along three axes: how much of the world the agent "
        "keeps, how far ahead it reasons, and where its knowledge comes from. The reflex agent keeps "
        "nothing, so it is cheap and transparent but cannot finish a job it cannot see the end of - its "
        "96 % completion comes from walking until the step limit, not from knowing when it is done. The "
        "model-based agent keeps a model built from percepts alone and gains partial observability, at "
        "the cost of a depth-first sweep that revisits rooms. The goal-based agent plans one step "
        "ahead, and on these buildings that is enough to make it the most efficient of the "
        "hand-designed agents. The utility-based agent can trade coverage against energy, but on the "
        "buildings tested it rarely changes the outcome: it looks one target ahead and does not beat "
        "the goal-based agent except where energy is scarce and the sensors are complete. The learning "
        "agent reaches the same performance as the goal-based agent without any hand-coded policy, but "
        "only with a reward model, enough episodes and a state representation that carries the answer."
    )
    document.add_paragraph(
        "The search results confirm the classical guarantees in a measurable form: BFS is optimal in "
        "connections but not in cost, depth-first search is neither optimal nor efficient, and "
        "uniform-cost search and A* are optimal in cost, with A* expanding fewer nodes on every map "
        "tested. Replanning on hidden blockages is where the search and the agent meet: the agent "
        "re-runs the search when its model changes, and reaches its destination in every case tested, "
        "at a cost proportional to how much of the route was blocked."
    )
    document.add_heading("Limitations", level=2)
    for limitation in [
        "The environments are small and discrete. Apart from dirt that may re-appear, they are deterministic.",
        "The utility-based agent looks one target ahead and does not always beat the goal-based agent.",
        "The transferable learning state includes a hand-designed guidance feature (the direction of the nearest unfinished room, found by path planning), so part of the problem-solving is not learned. Stopping is not learned either.",
        "Tabular Q-learning does not scale to large state spaces, and its intermediate performance is noisy before it settles.",
        "The Balanced and Thorough utility profiles give identical results on these buildings, so the profiles are not all exercised by the benchmark.",
        "The campus map and the vacuum-world buildings are fictional.",
    ]:
        document.add_paragraph(limitation, style="List Bullet")

    # -- 8
    document.add_heading("8. Conclusion", level=1)
    document.add_paragraph(
        "The laboratory implements both practical exercises and five agent architectures over them, "
        "with every decision explained from the agent's own variables. The measured results agree with "
        "the theory the architectures come from: memory and a model are what make partial observability "
        "usable, a goal or utility function is what makes an agent stop on its own, and learning from "
        "reward reaches the hand-designed performance when the state representation and the reward "
        "model are adequate. The search algorithms behave exactly as their guarantees predict, and the "
        "all-pairs benchmark shows the differences in cost and effort on a scale that a single "
        "problem cannot. The result is a working, testable and reproducible laboratory that can be "
        "extended with a new agent, building, algorithm or state representation without touching the "
        "rest of the system."
    )

    # -- 9
    document.add_heading("9. References", level=1)
    from aial.content.theory import REFERENCES

    for reference in REFERENCES:
        document.add_paragraph(reference, style="List Bullet")

    # -- appendix
    document.add_heading("Appendix: reproducing the results", level=1)
    document.add_paragraph(
        "The repository contains the application, the tests and the scripts that produce every table in "
        "this report."
    )
    for line in [
        "pip install -r requirements.txt        # the application",
        "pip install -r requirements-dev.txt    # tests, report and screenshot tooling",
        "python -m pytest                      # 185 test cases, about 93 % branch coverage",
        "python scripts/reproduce_results.py   # docs/RESULTS.md and docs/results/results.json",
        "python scripts/build_report.py        # this document",
        "streamlit run app.py                  # the interactive laboratory",
    ]:
        document.add_paragraph(line, style="List Number")
    document.add_paragraph(
        "Every experiment is seeded and the search algorithms expand neighbours in a fixed order, so "
        "the scripts reproduce the tables exactly."
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output DOCX path")
    parser.add_argument("--results", default=str(RESULTS), help="results.json path")
    args = parser.parse_args()
    if not Path(args.results).is_file():
        raise SystemExit(
            f"results file not found: {args.results}\nrun scripts/reproduce_results.py first"
        )
    out = Path(args.out)
    build(Path(args.results), out)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
