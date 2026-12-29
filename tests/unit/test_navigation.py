"""The destination-search agent and the side-by-side algorithm comparison."""

import pytest

from aial.algorithms.search import ALGORITHMS, run_search
from aial.environments.graph import LocationGraph
from aial.environments.maps import campus_map, map_preset, romania_map
from aial.navigation.comparison import compare_algorithms, default_heuristic
from aial.navigation.navigator import DestinationSearchAgent

START, GOAL = "Main Gate", "Innovation Hub"
HIDDEN = [("Computer Lab", "Engineering"), ("Library", "Computer Lab")]


def test_agent_follows_a_cheapest_route_and_stops():
    agent = DestinationSearchAgent(campus_map(), START, GOAL).run()
    assert agent.status == "arrived"
    assert agent.cost == run_search("ucs", campus_map(), START, GOAL).cost
    assert agent.steps[-1].selected == "STOP"
    assert len(agent.searches) == 1  # no replanning needed


def test_agent_senses_blocked_paths_and_replans():
    agent = DestinationSearchAgent(campus_map(), START, GOAL, hidden_blocks=HIDDEN).run()
    assert agent.status == "arrived"
    assert any(step.replanned for step in agent.steps)
    used = {frozenset(pair) for pair in zip(agent.route, agent.route[1:])}
    assert not used & {frozenset(pair) for pair in HIDDEN}
    truth = campus_map()
    for u, v in HIDDEN:
        truth.block_edge(u, v)
    assert agent.cost >= run_search("ucs", truth, START, GOAL).cost


def test_agent_reports_an_unreachable_destination():
    graph = LocationGraph("line")
    for index, name in enumerate(["A", "B", "C"]):
        graph.add_node(name, index, 0)
    graph.add_edge("A", "B", 1)
    graph.add_edge("B", "C", 1)
    agent = DestinationSearchAgent(graph, "A", "C", hidden_blocks=[("B", "C")]).run()
    assert agent.status == "unreachable"
    assert "unreachable" in agent.steps[-1].outcome


def test_step_after_finishing_does_nothing():
    agent = DestinationSearchAgent(campus_map(), START, START).run()
    assert agent.status == "arrived" and agent.cost == 0
    assert agent.step() is None
    agent.reset()
    assert not agent.finished and agent.route == [START]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_algorithm_can_drive_the_agent(algorithm):
    agent = DestinationSearchAgent(campus_map(), START, GOAL, algorithm=algorithm).run()
    assert agent.status == "arrived"
    assert agent.route == agent.searches[0].path


def test_default_heuristic_depends_on_the_map():
    assert default_heuristic(romania_map(), "Bucharest") == "textbook"
    assert default_heuristic(romania_map(), "Arad") == "euclidean"
    assert default_heuristic(romania_map().with_unit_costs(), "Bucharest") == "euclidean"
    assert default_heuristic(map_preset("campus"), GOAL) == "euclidean"


def test_comparison_measures_all_four_algorithms():
    runs = compare_algorithms(campus_map(), START, GOAL, repeats=3)
    assert set(runs) == set(ALGORITHMS)
    for run in runs.values():
        assert run.result.found
        assert run.cost_ratio >= 1
        assert run.median_microseconds > 0
        assert run.peak_memory_kib > 0
    assert runs["ucs"].cost_ratio == runs["astar"].cost_ratio == 1
