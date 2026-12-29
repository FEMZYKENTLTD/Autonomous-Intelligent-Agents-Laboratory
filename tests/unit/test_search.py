"""BFS, DFS, UCS and A*: correctness, optimality conditions and error handling."""

import itertools

import networkx as nx
import pytest

from aial.algorithms.heuristics import analyse_heuristic, make_heuristic
from aial.algorithms.search import ALGORITHMS, run_search
from aial.core.exceptions import ConfigurationError, InvalidNodeError
from aial.environments.graph import LocationGraph
from aial.environments.maps import campus_map, map_preset, romania_map, teaching_graph

MAPS = ("campus", "romania", "teaching")


def solve(algorithm, graph, start, goal, heuristic_name="euclidean", **kwargs):
    heuristic = make_heuristic(heuristic_name, graph, goal) if algorithm == "astar" else None
    return run_search(algorithm, graph, start, goal, heuristic, **kwargs)


def test_romania_reproduces_the_textbook_results():
    graph = romania_map()
    results = {a: solve(a, graph, "Arad", "Bucharest", "textbook") for a in ALGORITHMS}
    assert results["bfs"].path == ["Arad", "Sibiu", "Fagaras", "Bucharest"]
    assert results["bfs"].cost == 450
    assert results["ucs"].path == ["Arad", "Sibiu", "Rimnicu Vilcea", "Pitesti", "Bucharest"]
    assert results["ucs"].cost == results["astar"].cost == 418
    assert results["astar"].nodes_expanded == 5 < results["ucs"].nodes_expanded == 12


@pytest.mark.parametrize("name", MAPS)
def test_ucs_and_astar_are_optimal_on_every_pair(name):
    graph = map_preset(name)
    truth = dict(nx.all_pairs_dijkstra_path_length(graph.to_networkx()))
    for start, goal in itertools.permutations(graph.nodes, 2):
        for algorithm in ("ucs", "astar"):
            result = solve(algorithm, graph, start, goal, record_trace=False)
            assert result.cost == pytest.approx(truth[start][goal]), (algorithm, start, goal)


@pytest.mark.parametrize("name", MAPS)
def test_bfs_finds_the_fewest_connections_and_dfs_a_valid_path(name):
    graph = map_preset(name)
    hops = dict(nx.all_pairs_shortest_path_length(graph.to_networkx()))
    for start, goal in itertools.permutations(graph.nodes, 2):
        assert solve("bfs", graph, start, goal, record_trace=False).moves == hops[start][goal]
        path = solve("dfs", graph, start, goal, record_trace=False).path
        assert path[0] == start and path[-1] == goal
        assert len(path) == len(set(path))
        assert all(graph.has_edge(u, v) for u, v in zip(path, path[1:]))


def test_bfs_is_cheapest_when_all_steps_cost_the_same():
    graph = campus_map().with_unit_costs()
    truth = dict(nx.all_pairs_dijkstra_path_length(graph.to_networkx()))
    for start, goal in itertools.permutations(graph.nodes, 2):
        assert solve("bfs", graph, start, goal).cost == truth[start][goal]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_blocked_connections_are_never_used(algorithm):
    graph = teaching_graph()
    start, goal = graph.nodes[0], graph.nodes[-1]
    path = solve("ucs", graph, start, goal).path
    graph.block_edge(path[0], path[1])
    result = solve(algorithm, graph, start, goal)
    assert result.found
    assert (path[0], path[1]) not in zip(result.path, result.path[1:])


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_unreachable_blocked_and_trivial_requests(algorithm):
    graph = LocationGraph("islands")
    for index, name in enumerate("ABC"):
        graph.add_node(name, index, 0)
    graph.add_edge("A", "B", 1)
    assert not solve(algorithm, graph, "A", "C").found
    assert "No route" in solve(algorithm, graph, "A", "C").message
    assert solve(algorithm, graph, "A", "A").path == ["A"]
    graph.block_node("B")
    blocked = solve(algorithm, graph, "A", "B")
    assert not blocked.found and "blocked" in blocked.message
    with pytest.raises(InvalidNodeError, match="unknown destination"):
        run_search(algorithm, graph, "A", "Z", lambda _: 0.0)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_trace_records_every_iteration(algorithm):
    result = solve(algorithm, campus_map(), "Main Gate", "Innovation Hub")
    assert len(result.trace) == result.iterations
    assert result.trace[0].node == "Main Gate"
    assert result.cost == campus_map().path_cost(result.path)


def test_invalid_algorithm_requests():
    graph = campus_map()
    with pytest.raises(ValueError, match="needs a heuristic"):
        run_search("astar", graph, "Main Gate", "Library")
    with pytest.raises(ValueError, match="unknown algorithm"):
        run_search("greedy", graph, "Main Gate", "Library")
    with pytest.raises(InvalidNodeError):
        run_search("bfs", LocationGraph(), "A", "B")


def test_negative_costs_are_rejected():
    graph = LocationGraph()
    graph.add_node("A")
    graph.add_node("B")
    with pytest.raises(ConfigurationError):
        graph.add_edge("A", "B", -1)


@pytest.mark.parametrize("name", MAPS)
@pytest.mark.parametrize("heuristic_name", ["euclidean", "manhattan", "zero"])
def test_geometric_heuristics_are_admissible_and_consistent(name, heuristic_name):
    graph = map_preset(name)
    for goal in graph.nodes:
        report = analyse_heuristic(graph, goal, make_heuristic(heuristic_name, graph, goal))
        assert report.admissible and report.consistent, goal


def test_textbook_heuristic_is_admissible_but_only_for_bucharest():
    graph = romania_map()
    report = analyse_heuristic(graph, "Bucharest", make_heuristic("textbook", graph, "Bucharest"))
    assert report.admissible and report.consistent
    with pytest.raises(ConfigurationError):
        make_heuristic("textbook", graph, "Arad")


def test_overestimating_heuristic_is_detected():
    graph = campus_map()
    heuristic = make_heuristic("overestimate", graph, "Innovation Hub")
    report = analyse_heuristic(graph, "Innovation Hub", heuristic)
    assert not report.admissible
    assert "suboptimal" in report.verdict
    result = run_search("astar", graph, "Main Gate", "Innovation Hub", heuristic)
    assert result.cost > run_search("ucs", graph, "Main Gate", "Innovation Hub").cost
