"""Convert results into pandas tables for display and export."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from aial.algorithms.search import ALGORITHM_TITLES
from aial.navigation.comparison import AlgorithmRun
from aial.vacuum.comparison import ComparisonRow


SHORT_AGENT_NAMES = {
    "Simple Reflex Agent": "Reflex",
    "Model-Based Reflex Agent": "Model",
    "Goal-Based Agent": "Goal",
    "Utility-Based Agent": "Utility",
    "Learning Agent (Q-learning)": "Learning",
}


def short_agent_name(name: str) -> str:
    """A compact label for chart axes."""
    return SHORT_AGENT_NAMES.get(name, name)


def comparison_table(rows: list[ComparisonRow]) -> pd.DataFrame:
    """One row per agent for a single shared scenario."""
    records = []
    for row in rows:
        m = row.metrics
        records.append(
            {
                "Agent": row.agent,
                "Completed": m.complete,
                "Declared done": m.agent_declared_done,
                "Actions": m.steps,
                "Actions until clean": m.steps_to_clean,
                "Energy": m.energy,
                "Energy until clean": m.energy_to_clean,
                "Moves": m.movements,
                "Sucks": m.cleaning_actions,
                "Wasted sucks": m.wasted_cleaning_actions,
                "Rooms visited": m.visited_rooms,
                "Coverage %": round(100 * m.coverage, 1),
                "New rooms per move": round(m.movement_efficiency, 2),
                "ms per decision": round(row.decision_ms, 3),
                "Relies on": row.assumptions,
            }
        )
    return pd.DataFrame(records)


def search_table(runs: Mapping[str, AlgorithmRun]) -> pd.DataFrame:
    """One row per algorithm for a single search problem."""
    records = []
    for name, run in runs.items():
        r = run.result
        records.append(
            {
                "Algorithm": ALGORITHM_TITLES[name],
                "Found": r.found,
                "Route": " → ".join(r.path) if r.found else "-",
                "Moves": r.moves if r.found else None,
                "Cost": r.cost if r.found else None,
                "Cost / optimal": None if run.cost_ratio is None else round(run.cost_ratio, 3),
                "Expanded": r.nodes_expanded,
                "Generated": r.generated,
                "Max frontier": r.max_frontier,
                "Median µs": round(run.median_microseconds, 1),
                "Peak KiB": round(run.peak_memory_kib, 1),
            }
        )
    return pd.DataFrame(records)
