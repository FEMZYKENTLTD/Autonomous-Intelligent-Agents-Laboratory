"""Benchmarks over many environments and many search problems."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

import pandas as pd

from aial.agents.registry import AGENT_NAMES, AGENT_TYPES, create_agent
from aial.agents.utility_based import UtilityWeights
from aial.algorithms.heuristics import make_heuristic
from aial.algorithms.search import ALGORITHM_TITLES, ALGORITHMS, run_search
from aial.core.agent import Agent
from aial.environments.graph import LocationGraph
from aial.environments.scenarios import random_scenario
from aial.environments.vacuum_world import VacuumScenario
from aial.learning.vacuum_training import LearnedPolicy
from aial.navigation.comparison import default_heuristic
from aial.vacuum.comparison import AgentFactory
from aial.vacuum.simulation import DEFAULT_MAX_STEPS, VacuumSimulation

# Seeds used for benchmark buildings. Training uses 100,000+ and held-out
# evaluation 900,000+, so benchmark buildings are never seen during training.
BENCHMARK_SEED_BASE = 500_000
BENCHMARK_SIZES: tuple[tuple[int, int], ...] = ((4, 4), (5, 5), (4, 6), (6, 6))



def agent_factories(
    policy: LearnedPolicy | None,
    kinds: tuple[str, ...] = AGENT_TYPES,
    weights: UtilityWeights | None = None,
    reflex_policy: str = "random",
    seed: int = 0,
) -> dict[str, AgentFactory]:
    """Factories (name -> scenario -> agent) for the requested architectures."""
    factories: dict[str, AgentFactory] = {}
    for kind in kinds:
        if kind == "learning" and policy is None:
            continue

        def factory(scenario: VacuumScenario, kind: str = kind) -> Agent:
            return create_agent(
                kind,
                labeler=scenario.layout.label,
                seed=seed,
                reflex_policy=reflex_policy,
                weights=weights,
                policy=policy,
            )

        factories[AGENT_NAMES[kind]] = factory
    return factories


def random_suite(
    count: int,
    *,
    sizes: tuple[tuple[int, int], ...] = BENCHMARK_SIZES,
    obstacle_density: float = 0.2,
    dirt_density: float = 0.4,
    carpet_density: float = 0.1,
    seed: int = BENCHMARK_SEED_BASE,
    sensor: str = "local",
    dirt_spawn_rate: float = 0.0,
) -> list[VacuumScenario]:
    """``count`` reproducible, fully connected random buildings."""
    scenarios = []
    for index in range(count):
        rows, cols = sizes[index % len(sizes)]
        scenarios.append(
            random_scenario(
                rows,
                cols,
                obstacle_density=obstacle_density,
                dirt_density=dirt_density,
                carpet_density=carpet_density,
                seed=seed + index,
                sensor=sensor,
                dirt_spawn_rate=dirt_spawn_rate,
            )
        )
    return scenarios


def benchmark_agents(
    scenarios: list[VacuumScenario],
    factories: Mapping[str, AgentFactory],
    max_steps: int = DEFAULT_MAX_STEPS,
    progress: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    """Run every agent in every scenario; one row of metrics per run."""
    records = []
    total = len(scenarios) * len(factories)
    for s_index, scenario in enumerate(scenarios):
        for name, factory in factories.items():
            agent = factory(scenario)
            simulation = VacuumSimulation(scenario, agent, max_steps=max_steps)
            started = time.perf_counter()
            simulation.run()
            elapsed = time.perf_counter() - started
            metrics = simulation.metrics()
            records.append(
                {
                    "scenario": s_index,
                    "building": scenario.name,
                    "agent": name,
                    "kind": agent.kind,
                    **metrics.as_dict(),
                    "decision_ms": 1000 * elapsed / max(1, len(simulation.records)),
                }
            )
            if progress:
                progress(len(records) / total)
    return pd.DataFrame(records)


def summarise_agents(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean performance per agent. 'Until clean' means only over completed runs."""
    rows = []
    for agent, group in runs.groupby("agent", sort=False):
        completed = group[group["complete"]]
        rows.append(
            {
                "Agent": agent,
                "Runs": len(group),
                "Completion %": round(100 * group["complete"].mean(), 1),
                "Declared done %": round(100 * group["agent_declared_done"].mean(), 1),
                "Actions until clean": round(completed["steps_to_clean"].astype(float).mean(), 1)
                if len(completed)
                else None,
                "Energy until clean": round(completed["energy_to_clean"].astype(float).mean(), 1)
                if len(completed)
                else None,
                "Actions (total)": round(group["steps"].mean(), 1),
                "Energy (total)": round(group["energy"].mean(), 1),
                "Wasted sucks": round(group["wasted_cleaning_actions"].mean(), 2),
                "Coverage %": round(100 * group["coverage"].mean(), 1),
                "ms per decision": round(group["decision_ms"].mean(), 3),
            }
        )
    return pd.DataFrame(rows)


def benchmark_search(graph: LocationGraph, heuristic_name: str | None = None) -> pd.DataFrame:
    """Run all four algorithms for every ordered pair of locations."""
    records = []
    for start in graph.nodes:
        for goal in graph.nodes:
            if start == goal:
                continue
            name = heuristic_name or default_heuristic(graph, goal)
            heuristic = make_heuristic(name, graph, goal)
            optimal = run_search("ucs", graph, start, goal, record_trace=False)
            for algorithm in ALGORITHMS:
                result = run_search(
                    algorithm,
                    graph,
                    start,
                    goal,
                    heuristic if algorithm == "astar" else None,
                    record_trace=False,
                )
                ratio = None
                if result.found and optimal.found:
                    ratio = result.cost / optimal.cost if optimal.cost else 1.0
                records.append(
                    {
                        "start": start,
                        "goal": goal,
                        "algorithm": ALGORITHM_TITLES[algorithm],
                        "found": result.found,
                        "cost": result.cost if result.found else None,
                        "moves": result.moves if result.found else None,
                        "expanded": result.nodes_expanded,
                        "cost_ratio": ratio,
                    }
                )
    return pd.DataFrame(records)


def summarise_search(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algorithm, group in runs.groupby("algorithm", sort=False):
        ratios = group["cost_ratio"].dropna().astype(float)
        rows.append(
            {
                "Algorithm": algorithm,
                "Problems": len(group),
                "Solved %": round(100 * group["found"].mean(), 1),
                "Cheapest route %": round(100 * (ratios <= 1 + 1e-9).mean(), 1),
                "Mean cost / optimal": round(ratios.mean(), 3),
                "Worst cost / optimal": round(ratios.max(), 3),
                "Mean nodes expanded": round(group["expanded"].mean(), 2),
            }
        )
    return pd.DataFrame(rows)
