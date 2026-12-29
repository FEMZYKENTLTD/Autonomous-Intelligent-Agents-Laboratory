"""End-to-end runs of both practical exercises."""

import itertools
import json

import pytest

from aial.agents.registry import AGENT_TYPES, create_agent
from aial.algorithms.search import ALGORITHMS, run_search
from aial.environments.maps import campus_map
from aial.environments.scenarios import PRESETS, load_scenario, preset, save_scenario
from aial.environments.vacuum_world import VacuumScenario
from aial.navigation.navigator import DestinationSearchAgent
from aial.vacuum.simulation import VacuumSimulation


# -- Exercise 1: the vacuum-cleaner agent ------------------------------------------------------
@pytest.mark.parametrize("key", list(PRESETS))
@pytest.mark.parametrize("kind", AGENT_TYPES)
def test_every_agent_cleans_every_preset_building(kind, key, local_policy):
    scenario = preset(key)
    sim = VacuumSimulation(scenario, create_agent(kind, policy=local_policy)).run()
    metrics = sim.metrics()
    assert metrics.complete, sim.finish_reason
    assert metrics.remaining_dirty_rooms == 0
    if kind == "simple_reflex":
        assert not metrics.agent_declared_done  # it cannot know when it has finished
    else:
        assert metrics.agent_declared_done
        assert metrics.steps < 200


def test_action_log_and_metrics_agree():
    sim = VacuumSimulation(preset("apartment"), create_agent("goal_based")).run()
    log = sim.action_log()
    metrics = sim.metrics()
    assert len(log) == metrics.steps + 1  # the final STOP costs nothing
    assert log[-1]["action"] == "STOP"
    assert sum(row["action"] == "SUCK" for row in log) == metrics.cleaning_actions
    assert log[-1]["energy"] == metrics.energy


def test_new_dirt_is_cleaned_once_the_agent_can_sense_it():
    sim = VacuumSimulation(preset("classic"), create_agent("model_based")).run()
    assert sim.finished
    sim.env.add_dirt((0, 0))  # the agent stands in B1 and has local sensors
    sim.resume()
    sim.run()
    assert not sim.metrics().complete
    sim.env.add_dirt(sim.env.position)
    sim.resume()
    sim.run()
    assert sim.env.position not in sim.env.dirt


def test_full_sensing_agents_return_for_new_dirt():
    scenario = VacuumScenario.from_dict(preset("classic").to_dict() | {"sensor": "full"})
    sim = VacuumSimulation(scenario, create_agent("goal_based")).run()
    sim.env.add_dirt((0, 0))
    sim.resume()
    sim.run()
    assert sim.metrics().complete


def test_an_exhausted_battery_cannot_be_resumed():
    data = preset("apartment").to_dict() | {"battery": 6}
    scenario = VacuumScenario.from_dict(data)
    sim = VacuumSimulation(scenario, create_agent("goal_based")).run()
    assert "battery" in sim.finish_reason
    sim.resume()
    assert sim.finished
    assert sim.metrics().energy <= 6


def test_step_limit_is_reported_and_extended_on_resume():
    sim = VacuumSimulation(preset("office"), create_agent("goal_based"), max_steps=10).run()
    assert sim.finish_reason == "Step limit of 10 reached."
    sim.resume()
    sim.run()
    assert sim.metrics().complete


def test_stop_when_clean_halts_the_reflex_agent():
    sim = VacuumSimulation(
        preset("studio"), create_agent("simple_reflex"), stop_when_clean=True
    ).run()
    assert sim.metrics().complete
    assert "halted by the simulator" in sim.finish_reason


def test_saved_scenarios_can_be_reloaded(tmp_path):
    path = tmp_path / "scenario.json"
    scenario = preset("maze")
    save_scenario(scenario, path)
    assert json.loads(path.read_text())["name"] == scenario.name
    assert load_scenario(path) == scenario


# -- Exercise 2: searching for a destination ---------------------------------------------------
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_agent_reaches_every_destination_from_every_start(algorithm):
    graph = campus_map()
    for start, goal in itertools.permutations(graph.nodes, 2):
        agent = DestinationSearchAgent(graph, start, goal, algorithm=algorithm).run()
        assert agent.status == "arrived", (start, goal)
        assert agent.route[-1] == goal
        if algorithm in ("ucs", "astar"):
            assert agent.cost == run_search("ucs", graph, start, goal).cost
