#!/usr/bin/env python3
"""Reproduce every experimental result quoted in the documentation and the report.

Usage (from the repository root)::

    python scripts/reproduce_results.py

It writes ``docs/results/results.json`` (read by ``scripts/build_report.py``) and
``docs/RESULTS.md``. Every number is deterministic: buildings, dirt, agent choices and
learning all use fixed seeds, and machine-dependent timings are left out. It takes about a
minute on a laptop.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aial.agents import GoalBasedAgent  # noqa: E402
from aial.agents.registry import AGENT_NAMES, AGENT_TYPES  # noqa: E402
from aial.agents.utility_based import WEIGHT_PROFILES  # noqa: E402
from aial.analytics import (  # noqa: E402
    agent_factories,
    benchmark_agents,
    benchmark_search,
    random_suite,
    search_table,
    summarise_agents,
    summarise_search,
)
from aial.analytics.tables import short_agent_name  # noqa: E402
from aial.environments.maps import DEFAULT_ENDPOINTS, map_preset  # noqa: E402
from aial.environments.scenarios import PRESETS, preset, random_scenario  # noqa: E402
from aial.learning.imitation import train_imitation  # noqa: E402
from aial.learning.navigation_training import NavigationConfig, train_navigation  # noqa: E402
from aial.learning.vacuum_training import (  # noqa: E402
    TrainingConfig,
    optimal_cost,
    train_exact_policy,
    train_local_policy,
)
from aial.navigation import DestinationSearchAgent, compare_algorithms  # noqa: E402
from aial.vacuum.simulation import VacuumSimulation  # noqa: E402

LOCAL_CONFIG = TrainingConfig(episodes=1500, max_steps=150)  # the app's default
EXACT_CONFIG = TrainingConfig(episodes=4000)  # the app's default
BATTERY_SIZES = ((4, 4), (5, 5), (4, 6), (6, 6))
BUILDINGS = 100


def _number(value, digits: int = 2):
    if value is None:
        return None
    value = round(float(value), digits)
    return int(value) if value == int(value) else value


def _records(frame) -> list[dict]:
    """JSON-ready rows (NumPy scalars become Python numbers, missing values None)."""
    return json.loads(frame.to_json(orient="records"))


def presets(policy) -> list[dict]:
    rows = []
    for key in PRESETS:
        scenario = preset(key)
        for name, factory in agent_factories(policy).items():
            simulation = VacuumSimulation(scenario, factory(scenario)).run()
            metrics = simulation.metrics()
            rows.append(
                {
                    "Building": scenario.name,
                    "Agent": short_agent_name(name),
                    "Accessible rooms": f"{metrics.accessible_rooms}/{metrics.total_rooms}",
                    "Completed": metrics.complete,
                    "Actions until clean": metrics.steps_to_clean,
                    "Energy until clean": _number(metrics.energy_to_clean),
                    "Actions (total)": metrics.steps,
                    "Energy (total)": _number(metrics.energy),
                }
            )
    return rows


def random_buildings(policy) -> list[dict]:
    runs = benchmark_agents(random_suite(BUILDINGS), agent_factories(policy))
    table = summarise_agents(runs).drop(columns="ms per decision")
    return _records(table)


def utility_profiles(policy) -> list[dict]:
    rows = []
    suite = random_suite(BUILDINGS)
    for profile, weights in WEIGHT_PROFILES.items():
        factories = agent_factories(policy, kinds=("utility_based",), weights=weights)
        runs = benchmark_agents(suite, factories)
        rows.append(
            {
                "Weights": profile,
                "Completion %": _number(100 * runs["complete"].mean(), 1),
                "Actions (total)": _number(runs["steps"].mean(), 1),
                "Energy (total)": _number(runs["energy"].mean(), 1),
                "Dirt removed": _number(runs["dirt_units_removed"].mean()),
            }
        )
    return rows


def battery(policies) -> list[dict]:
    """Mean dirt units removed when the battery runs out before the job is done."""
    rows = []
    for sensor, policy in policies.items():
        for capacity in (20, 30, 45):
            suite = [
                replace(
                    random_scenario(
                        *BATTERY_SIZES[i % 4],
                        obstacle_density=0.2,
                        dirt_density=0.4,
                        carpet_density=0.15,
                        max_dirt_level=3,
                        seed=600_000 + i,
                        sensor=sensor,
                    ),
                    battery=float(capacity),
                )
                for i in range(BUILDINGS)
            ]
            row = {"Sensors": sensor, "Battery": capacity}
            others = tuple(k for k in AGENT_TYPES if k != "utility_based")
            runs = benchmark_agents(suite, agent_factories(policy, kinds=others))
            for kind in others:
                mean = runs.loc[runs["kind"] == kind, "dirt_units_removed"].mean()
                row[short_agent_name(AGENT_NAMES[kind])] = _number(mean)
            for profile, weights in WEIGHT_PROFILES.items():
                factories = agent_factories(policy, kinds=("utility_based",), weights=weights)
                mean = benchmark_agents(suite, factories)["dirt_units_removed"].mean()
                row[f"Utility ({profile})"] = _number(mean)
            rows.append(row)
    return rows


def single_searches() -> dict[str, list[dict]]:
    results = {}
    for key, start, goal in [
        ("campus", "Main Gate", "Innovation Hub"),
        ("romania", "Arad", "Bucharest"),
    ]:
        graph = map_preset(key)
        table = search_table(compare_algorithms(graph, start, goal))
        results[f"{graph.name}: {start} → {goal}"] = _records(
            table.drop(columns=["Median µs", "Peak KiB"])
        )
    return results


def all_pairs() -> dict[str, list[dict]]:
    graphs = [map_preset(key) for key in ("campus", "romania", "teaching")]
    graphs.append(map_preset("romania").with_unit_costs())
    return {graph.name: _records(summarise_search(benchmark_search(graph))) for graph in graphs}


def replanning() -> list[dict]:
    cases = {
        "nothing blocked": [],
        "Computer Lab–Engineering": [("Computer Lab", "Engineering")],
        "Computer Lab–Engineering and Library–Computer Lab": [
            ("Computer Lab", "Engineering"),
            ("Library", "Computer Lab"),
        ],
    }
    rows = []
    for label, blocks in cases.items():
        agent = DestinationSearchAgent(
            map_preset("campus"), "Main Gate", "Innovation Hub", hidden_blocks=blocks
        ).run()
        rows.append(
            {
                "Hidden blocked paths": label,
                "Outcome": agent.status,
                "Distance walked (m)": _number(agent.cost),
                "Moves": len(agent.route) - 1,
                "Searches": len(agent.searches),
                "Route walked": " → ".join(agent.route),
            }
        )
    return rows


def vacuum_learning(local) -> dict:
    exact = train_exact_policy(preset("studio"), EXACT_CONFIG)
    results = {}
    for label, policy in (("Local features", local), ("Exact state (studio)", exact)):
        before, after = policy.before_after()
        teacher = []
        for scenario in policy.evaluation_scenarios:
            agent = GoalBasedAgent(scenario.layout.label)
            run = VacuumSimulation(scenario, agent, max_steps=policy.config.max_steps).run()
            teacher.append(run.metrics().steps)
        entry = {
            "episodes": policy.config.episodes,
            "states": len(policy.table),
            "q_updates": policy.table.updates,
            "held_out_situations": len(policy.evaluation_scenarios),
            "rows": [
                {
                    "Policy": "Before training",
                    "Completion %": _number(100 * before.completion_rate, 1),
                    "Mean actions": _number(before.mean_steps, 1),
                    "Mean energy": _number(before.mean_energy, 1),
                    "Mean reward": _number(before.mean_reward, 1),
                },
                {
                    "Policy": "After training",
                    "Completion %": _number(100 * after.completion_rate, 1),
                    "Mean actions": _number(after.mean_steps, 1),
                    "Mean energy": _number(after.mean_energy, 1),
                    "Mean reward": _number(after.mean_reward, 1),
                },
            ],
            "goal_planner_mean_actions": _number(sum(teacher) / len(teacher), 1),
        }
        if policy.representation == "exact":
            best = [optimal_cost(s) for s in policy.evaluation_scenarios]
            entry["optimal_mean_actions"] = _number(sum(best) / len(best), 1)
        evaluations = policy.history.evaluations
        entry["checkpoints"] = [
            {"episode": e.episode, "completion": e.completion_rate, "actions": e.mean_steps}
            for e in evaluations
        ]
        entry["training_rewards"] = [round(e.reward, 2) for e in policy.history.episodes]
        results[label] = entry
    return results


def navigation_learning() -> list[dict]:
    rows = []
    for key, (start, goal) in DEFAULT_ENDPOINTS.items():
        graph = map_preset(key)
        for seed in range(5):
            training = train_navigation(graph, start, goal, NavigationConfig(seed=seed))
            path = training.greedy_path
            first = next(
                (
                    episode
                    for episode, cost in training.checkpoints
                    if cost is not None and abs(cost - training.optimal_cost) < 1e-9
                ),
                None,
            )
            rows.append(
                {
                    "Map": graph.name,
                    "Seed": seed,
                    "Learned cost": None if path is None else _number(graph.path_cost(path)),
                    "Optimal cost (UCS)": _number(training.optimal_cost),
                    "First optimal checkpoint": first,
                }
            )
    return rows


def imitation() -> list[dict]:
    def buildings(base: int, count: int):
        return [
            random_scenario(4, 5, obstacle_density=0.2, dirt_density=0.5, seed=base + i)
            for i in range(count)
        ]

    training, testing = buildings(500, 150), buildings(10_000, 40)
    rows = []
    for guidance in (True, False):
        result = train_imitation(training, testing, include_guidance=guidance)
        rows.append(
            {
                "Features": "with guidance" if guidance else "local only",
                "Training examples": result.training_examples,
                "Test accuracy %": _number(100 * result.test_accuracy, 1),
                "Tree completes %": _number(100 * result.learner_completion, 1),
                "Tree mean actions": _number(result.learner_mean_steps, 1),
                "Teacher mean actions": _number(result.teacher_mean_steps, 1),
            }
        )
    return rows


def collect() -> dict:
    policies = {
        "local": train_local_policy(LOCAL_CONFIG),
        "full": train_local_policy(LOCAL_CONFIG, sensor="full"),
    }
    return {
        "presets": presets(policies["local"]),
        "random_buildings": random_buildings(policies["local"]),
        "utility_profiles": utility_profiles(policies["local"]),
        "battery": battery(policies),
        "single_searches": single_searches(),
        "all_pairs": all_pairs(),
        "replanning": replanning(),
        "vacuum_learning": vacuum_learning(policies["local"]),
        "navigation_learning": navigation_learning(),
        "imitation": imitation(),
    }


# -- Markdown -----------------------------------------------------------------------------------
def md_table(rows: list[dict], columns: list[str] | None = None) -> str:
    columns = columns or list(rows[0])

    def cell(value) -> str:
        if value is None:
            return "–"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return f"{value:g}"
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(" --- " for _ in columns) + "|",
    ]
    lines += ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join(lines)


def pivot(rows: list[dict], value) -> list[dict]:
    """One row per preset building and one column per agent."""
    table: dict[str, dict] = {}
    for row in rows:
        entry = table.setdefault(row["Building"], {"Building": row["Building"]})
        entry[row["Agent"]] = value(row)
    return list(table.values())


def preset_tables(rows: list[dict]) -> str:
    def until_clean(row):
        if row["Actions until clean"] is None:
            return "not cleaned"
        return f"{row['Actions until clean']} / {row['Energy until clean']:g}"

    def total(row):
        return f"{row['Actions (total)']} / {row['Energy (total)']:g}"

    return (
        "Actions / energy until every accessible room is clean:\n\n"
        + md_table(pivot(rows, until_clean))
        + "\n\nActions / energy for the whole run:\n\n"
        + md_table(pivot(rows, total))
    )


def markdown(results: dict) -> str:
    office = next(r for r in results["presets"] if r["Building"].startswith("Office"))
    parts = [
        "# Experimental results",
        "All numbers come from `python scripts/reproduce_results.py`, which fixes every random "
        "seed, so running it again reproduces this file exactly. Timings are deliberately left "
        "out because they depend on the machine. Actions are counted as in the simulator: every "
        "move and every SUCK costs one action; STOP is not counted.",
        "## 1. Vacuum cleaner: the five preset buildings",
        preset_tables(results["presets"]),
        "The simple reflex agent cannot tell when the job is finished, so it keeps acting until "
        "the 500-action step limit. The other four stop by themselves; their whole-run totals can "
        "exceed the until-clean figures because they must still check unexplored rooms before "
        f"they know the building is clean. The office floor has {office['Accessible rooms']} "
        "accessible rooms (two are walled in).",
        f"## 2. Vacuum cleaner: {BUILDINGS} random buildings",
        "Sizes 4×4, 5×5, 4×6 and 6×6, 20 % obstacles, 40 % dirty rooms, local sensors, "
        "step limit 500 (seeds 500,000 upwards, never used for training). *Until clean* averages "
        "are over completed runs only.",
        md_table(results["random_buildings"]),
        "## 3. Utility weight profiles",
        "The same buildings, utility-based agent only. *Energy saver* deliberately leaves dirt "
        "behind when fetching it costs more than it is worth.",
        md_table(results["utility_profiles"]),
        "## 4. Battery-limited cleaning",
        f"{BUILDINGS} buildings with up to 3 units of dirt per room (seeds 600,000 upwards). The "
        "battery ends the run; the table shows the mean number of dirt units removed. With *full* "
        "sensors an agent sees all dirt in the building.",
        md_table(results["battery"]),
        "The utility-based agent does not dominate the goal-based agent: its advantage appears "
        "only when it can see where the dirt is and energy is scarce.",
        "## 5. Destination search: two single problems",
    ]
    for title, rows in results["single_searches"].items():
        parts += [f"**{title}**", md_table(rows)]
    parts += [
        "## 6. Destination search: every start–destination pair",
        "*Cheapest route %* is the share of problems where the algorithm found a route as cheap "
        "as the optimum (computed by uniform-cost search).",
    ]
    for title, rows in results["all_pairs"].items():
        parts += [f"**{title}**", md_table(rows)]
    parts += [
        "On weighted maps only UCS and A* (with an admissible heuristic) are always optimal. "
        "With unit costs BFS becomes optimal too. A* expands fewer nodes than UCS because the "
        "heuristic steers it towards the goal.",
        "## 7. Blocked paths and replanning",
        "Campus map, Main Gate → Innovation Hub, A* with the scaled straight-line heuristic. The "
        "agent discovers a blocked path only when it stands next to it, then searches again.",
        md_table(results["replanning"]),
        "## 8. Vacuum Q-learning",
        "Greedy policy (ε = 0) on held-out situations before and after training. *Goal planner* "
        "is the mean number of actions of the goal-based agent on the same situations.",
    ]
    for label, entry in results["vacuum_learning"].items():
        extra = f"Goal planner: {entry['goal_planner_mean_actions']:g} actions."
        if "optimal_mean_actions" in entry:
            extra += (
                f" Optimum for an agent that cannot see dirt elsewhere: "
                f"{entry['optimal_mean_actions']:g} actions."
            )
        parts += [
            f"**{label}** — {entry['episodes']:,} episodes, {entry['states']:,} states, "
            f"{entry['q_updates']:,} Q-updates, {entry['held_out_situations']} held-out "
            "situations",
            md_table(entry["rows"]),
            extra,
        ]
    parts += [
        "Held-out performance at intermediate checkpoints is noisy before it settles, so learning "
        "here should not be described as smooth convergence.",
        "## 9. Route Q-learning",
        "No map: the agent learns which connection to take from each location. Checkpoints every "
        "25 episodes, 800 episodes in total.",
        md_table(results["navigation_learning"]),
        "## 10. Supervised imitation of the goal-based agent",
        "A decision tree (depth ≤ 8) trained on 150 buildings and tested on 40 others. The "
        "*guidance* feature (direction of the nearest unfinished room) is computed by path "
        "planning, so it carries part of the teacher's intelligence.",
        md_table(results["imitation"]),
    ]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    results = collect()
    out = ROOT / "docs"
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "results" / "results.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (out / "RESULTS.md").write_text(markdown(results), encoding="utf-8")
    print(f"wrote {out / 'RESULTS.md'} and {out / 'results' / 'results.json'}")


if __name__ == "__main__":
    main()
