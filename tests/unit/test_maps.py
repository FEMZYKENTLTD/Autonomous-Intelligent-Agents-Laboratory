"""Location graphs, map presets and import/export."""

import json

import pytest

from aial.algorithms.search import run_search
from aial.core.exceptions import ConfigurationError, InvalidNodeError
from aial.environments.graph import LocationGraph
from aial.environments.maps import MAPS, campus_map, grid_graph, map_preset
from aial.environments.scenarios import corridor_maze, load_scenario


@pytest.mark.parametrize("key", list(MAPS))
def test_maps_round_trip_through_json(key):
    graph = map_preset(key)
    graph.block_edge(*graph.edges()[0][:2])
    graph.block_node(graph.nodes[1])
    clone = LocationGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    assert clone.to_dict() == graph.to_dict()
    assert clone.blocked_edges == graph.blocked_edges


def test_blocks_can_be_removed():
    graph = campus_map()
    graph.block_edge("Main Gate", "Admin Block")
    graph.block_node("Library")
    assert graph.is_blocked("Admin Block", "Main Gate")
    with pytest.raises(ConfigurationError, match="blocked"):
        graph.path_cost(["Main Gate", "Admin Block"])
    graph.unblock_edge("Main Gate", "Admin Block")
    graph.unblock_node("Library")
    assert graph.neighbors("Library")
    graph.block_node("Library")
    graph.clear_blocks()
    assert not graph.blocked_nodes and not graph.blocked_edges
    assert graph.to_networkx(include_blocked=True).number_of_nodes() == len(graph)


def test_grid_layout_converts_to_a_graph():
    layout = corridor_maze().layout
    graph = grid_graph(layout)
    assert len(graph) == len(layout.free_cells)
    result = run_search("ucs", graph, graph.nodes[0], graph.nodes[-1])
    assert result.found and result.cost >= result.moves


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"locations": [], "connections": []},
        {"locations": {"A": [0]}, "connections": []},
        {"locations": {"A": [0, 0]}, "connections": [["A"]]},
        {"locations": {"A": [float("nan"), 0]}, "connections": []},
        {"locations": {"A": [0, 0]}, "connections": [["A", "A", 1]]},
    ],
)
def test_invalid_map_data_is_rejected(data):
    with pytest.raises(ConfigurationError):
        LocationGraph.from_dict(data)


def test_unknown_names_are_reported():
    graph = campus_map()
    with pytest.raises(InvalidNodeError):
        graph.edge_cost("Main Gate", "Library")
    with pytest.raises(InvalidNodeError):
        graph.block_edge("Main Gate", "Library")
    with pytest.raises(InvalidNodeError):
        graph.neighbors("Atlantis")
    with pytest.raises(ConfigurationError):
        map_preset("atlantis")


def test_invalid_scenario_file_is_reported(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with pytest.raises(ConfigurationError, match="not valid JSON"):
        load_scenario(path)
