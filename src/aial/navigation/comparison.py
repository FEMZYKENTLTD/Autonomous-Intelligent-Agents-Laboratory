"""Run the four search algorithms on the same problem and measure them."""

from __future__ import annotations

import gc
import statistics
import time
import tracemalloc
from dataclasses import dataclass

from aial.algorithms.heuristics import make_heuristic
from aial.algorithms.result import SearchResult
from aial.algorithms.search import ALGORITHMS, run_search
from aial.environments.graph import LocationGraph


@dataclass(frozen=True)
class AlgorithmRun:
    result: SearchResult
    median_microseconds: float
    peak_memory_kib: float
    optimal_cost: float | None

    @property
    def cost_ratio(self) -> float | None:
        """Route cost divided by the cheapest possible cost (1.0 = optimal)."""
        if not self.result.found or self.optimal_cost is None:
            return None
        if self.optimal_cost == 0:
            return 1.0
        return self.result.cost / self.optimal_cost


def default_heuristic(graph: LocationGraph, goal: str) -> str:
    if graph.name == "Romania road map" and goal == "Bucharest":
        return "textbook"
    if graph.name.startswith("Grid"):
        return "manhattan"
    return "euclidean"


def _timed(algorithm, graph, start, goal, heuristic, repeats: int) -> float:
    samples = []
    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            begin = time.perf_counter_ns()
            run_search(algorithm, graph, start, goal, heuristic, record_trace=False)
            samples.append(time.perf_counter_ns() - begin)
    finally:
        if enabled:
            gc.enable()
    return statistics.median(samples) / 1000.0


def _peak_memory(algorithm, graph, start, goal, heuristic) -> float:
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base, _ = tracemalloc.get_traced_memory()
    run_search(algorithm, graph, start, goal, heuristic, record_trace=False)
    _, peak = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    return max(0, peak - base) / 1024.0


def compare_algorithms(
    graph: LocationGraph,
    start: str,
    goal: str,
    heuristic_name: str | None = None,
    repeats: int = 30,
) -> dict[str, AlgorithmRun]:
    """Run BFS, DFS, UCS and A* on one problem.

    Time is the median of ``repeats`` runs without trace recording (garbage
    collection paused). Memory is the peak traced by ``tracemalloc`` for one run.
    The optimal cost comes from UCS, which is optimal for non-negative costs.
    """
    heuristic = make_heuristic(heuristic_name or default_heuristic(graph, goal), graph, goal)
    results = {
        name: run_search(name, graph, start, goal, heuristic if name == "astar" else None)
        for name in ALGORITHMS
    }
    optimal = results["ucs"].cost if results["ucs"].found else None
    runs = {}
    for name, result in results.items():
        h = heuristic if name == "astar" else None
        runs[name] = AlgorithmRun(
            result=result,
            median_microseconds=_timed(name, graph, start, goal, h, repeats),
            peak_memory_kib=_peak_memory(name, graph, start, goal, h),
            optimal_cost=optimal,
        )
    return runs
