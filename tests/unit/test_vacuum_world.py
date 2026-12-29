"""The vacuum environment: energy model, sensors, dynamics and validation."""

from dataclasses import replace

import pytest
from conftest import corridor

from aial.core.actions import Action
from aial.core.exceptions import ConfigurationError
from aial.environments.grid import GridLayout
from aial.environments.scenarios import PRESETS, preset, random_scenario
from aial.environments.vacuum_world import VacuumEnvironment, VacuumScenario


def test_energy_model():
    layout = GridLayout(rows=1, cols=3, carpets=frozenset({(0, 1)}))
    env = VacuumEnvironment(VacuumScenario("t", layout, (0, 0)).with_dirt({(0, 0): 1}))
    assert env.execute(Action.SUCK).energy == 2  # cleaning
    wasted = env.execute(Action.SUCK)
    assert wasted.energy == 2
    assert wasted.dirt_removed == 0
    assert env.execute(Action.RIGHT).energy == 2  # into carpet
    assert env.execute(Action.RIGHT).energy == 1  # onto hard floor
    bump = env.execute(Action.RIGHT)
    assert (bump.energy, bump.success, bump.bumped, env.position) == (1, False, True, (0, 2))
    assert env.sense().bumped
    assert env.execute(Action.STOP).energy == 0
    assert env.energy_used == 8


def test_heavy_dirt_needs_several_cleaning_actions():
    env = VacuumEnvironment(corridor(2, {0: 3}))
    for expected_left in (2, 1, 0):
        env.execute(Action.SUCK)
        assert env.dirt.get((0, 0), 0) == expected_left
    assert env.is_clean()


def test_battery_refuses_unaffordable_actions():
    env = VacuumEnvironment(corridor(2, {0: 2}, battery=3.0))
    assert env.execute(Action.SUCK).success
    refused = env.execute(Action.SUCK)
    assert not refused.success
    assert env.energy_used == 2
    assert env.sense().battery_remaining == 1


@pytest.mark.parametrize(("sensor", "visible"), [("local", 1), ("adjacent", 4), ("full", 9)])
def test_sensor_modes_control_observability(sensor, visible):
    scenario = VacuumScenario("s", GridLayout(rows=3, cols=3), (0, 1), sensor=sensor)
    percept = VacuumEnvironment(scenario).sense()
    assert len(percept.cells) == visible  # B1 has three neighbours
    if sensor == "adjacent":
        neighbours = [c for c in percept.cells if c != percept.position]
        assert all(percept.cells[c].open_moves is None for c in neighbours)


def test_dirt_reappearance_is_independent_of_the_agent():
    scenario = random_scenario(4, 4, seed=3, dirt_spawn_rate=0.5)
    first, second = VacuumEnvironment(scenario), VacuumEnvironment(scenario)
    spawned_first = [first.execute(Action.SUCK).spawned_dirt for _ in range(30)]
    spawned_second = [second.execute(Action.RIGHT).spawned_dirt for _ in range(30)]
    # the rooms chosen for new dirt may differ only where the room was already dirty
    assert [s for s in spawned_first if s] and [s for s in spawned_second if s]
    for a, b in zip(spawned_first, spawned_second):
        if a and b:
            assert a == b


def test_reset_restores_the_initial_state():
    env = VacuumEnvironment(corridor(3, {2: 1}))
    env.execute(Action.RIGHT)
    env.add_dirt((0, 0))
    env.reset()
    assert (env.position, env.step_count, env.dirt) == ((0, 0), 0, {(0, 2): 1})


def test_obstacles_cannot_be_placed_on_the_agent():
    env = VacuumEnvironment(corridor(3, {}))
    with pytest.raises(ConfigurationError):
        env.add_obstacle((0, 0))
    env.add_obstacle((0, 1))
    assert env.accessible() == {(0, 0)}


@pytest.mark.parametrize(
    "changes",
    [
        {"start": (5, 5)},
        {"sensor": "sonar"},
        {"dirt_spawn_rate": 2.0},
        {"battery": 0.0},
        {"dirt": (((0, 0), 7),)},
    ],
)
def test_invalid_scenarios_are_rejected(changes):
    with pytest.raises(ConfigurationError):
        replace(corridor(3, {}), **changes)


@pytest.mark.parametrize("key", list(PRESETS))
def test_presets_round_trip_through_json_data(key):
    scenario = preset(key)
    assert VacuumScenario.from_dict(scenario.to_dict()) == scenario


def test_malformed_scenario_data_is_reported():
    with pytest.raises(ConfigurationError):
        VacuumScenario.from_dict({"layout": {"rows": "x"}})


def test_random_scenarios_are_reproducible_and_connected():
    first = random_scenario(5, 6, obstacle_density=0.3, seed=11)
    assert first == random_scenario(5, 6, obstacle_density=0.3, seed=11)
    assert first != random_scenario(5, 6, obstacle_density=0.3, seed=12)
    assert first.layout.reachable_from(first.start) == set(first.layout.free_cells)
