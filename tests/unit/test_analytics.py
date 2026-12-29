"""Benchmarks and result tables."""

from aial.agents.registry import AGENT_NAMES
from aial.analytics.benchmark import (
    agent_factories,
    benchmark_agents,
    benchmark_search,
    random_suite,
    summarise_agents,
    summarise_search,
)
from aial.analytics.tables import comparison_table, search_table, short_agent_name
from aial.environments.maps import map_preset, teaching_graph
from aial.environments.scenarios import classic_two_room
from aial.navigation.comparison import compare_algorithms
from aial.vacuum.comparison import compare_agents


def test_random_suite_is_reproducible():
    assert random_suite(6) == random_suite(6)
    assert len({s.layout.rows * s.layout.cols for s in random_suite(8)}) > 1


def test_agent_benchmark_runs_every_agent_on_every_building(local_policy):
    suite = random_suite(4)
    progress = []
    runs = benchmark_agents(suite, agent_factories(local_policy), progress=progress.append)
    assert len(runs) == 4 * len(AGENT_NAMES)
    assert progress[-1] == 1.0
    summary = summarise_agents(runs).set_index("Agent")
    assert summary.loc["Goal-Based Agent", "Completion %"] == 100
    assert summary.loc["Simple Reflex Agent", "Declared done %"] == 0
    assert (runs["dirt_units_removed"] >= 0).all()


def test_search_benchmark_covers_every_ordered_pair():
    graph = map_preset("teaching")
    runs = benchmark_search(graph)
    summary = summarise_search(runs).set_index("Algorithm")
    pairs = len(graph) * (len(graph) - 1)
    assert set(summary["Problems"]) == {pairs}
    assert summary.loc["Uniform-Cost Search", "Cheapest route %"] == 100
    assert summary.loc["A* Search", "Cheapest route %"] == 100


def test_comparison_tables_are_ready_for_display(local_policy):
    rows = compare_agents(classic_two_room(), agent_factories(local_policy), max_steps=50)
    table = comparison_table(rows)
    assert list(table["Agent"]) == list(AGENT_NAMES.values())
    assert {"Actions until clean", "Energy until clean", "Relies on", "ms per decision"} <= set(
        table.columns
    )
    assert [short_agent_name(a) for a in table["Agent"]] == [
        "Reflex",
        "Model",
        "Goal",
        "Utility",
        "Learning",
    ]
    graph = teaching_graph()
    frame = search_table(compare_algorithms(graph, graph.nodes[0], graph.nodes[-1], repeats=2))
    assert len(frame) == 4 and frame["Found"].all()
