"""Behaviour that distinguishes the five agent architectures."""

import pytest
from conftest import corridor

from aial.agents.learning_agent import LearningAgent
from aial.agents.registry import AGENT_TYPES, create_agent
from aial.agents.simple_reflex import SimpleReflexAgent
from aial.agents.utility_based import WEIGHT_PROFILES, UtilityBasedAgent, UtilityWeights
from aial.core.actions import Action
from aial.core.exceptions import ConfigurationError
from aial.environments.grid import GridLayout
from aial.environments.scenarios import classic_two_room, office_floor
from aial.environments.vacuum_world import VacuumEnvironment, VacuumScenario
from aial.learning.encoders import LocalFeatureEncoder
from aial.learning.q_learning import QTable
from aial.vacuum.simulation import VacuumSimulation


def actions(simulation: VacuumSimulation) -> list[Action]:
    return [record.decision.action for record in simulation.records]


# -- simple reflex ---------------------------------------------------------------------------
def test_reflex_rules_depend_only_on_the_current_percept():
    env = VacuumEnvironment(corridor(3, {1: 1}, start=1))
    agent = SimpleReflexAgent(policy="fixed")
    assert agent.act(env.sense()).action is Action.SUCK
    env.execute(Action.SUCK)
    assert agent.act(env.sense()).action is Action.RIGHT
    assert agent.model is None
    assert agent.internal_state()["memory"] == "none"


def test_reflex_agent_stops_only_when_boxed_in():
    env = VacuumEnvironment(VacuumScenario("box", GridLayout(rows=1, cols=1), (0, 0)))
    assert SimpleReflexAgent().act(env.sense()).action is Action.STOP


def test_reflex_fixed_priority_loops_and_never_finds_distant_dirt():
    # RIGHT from B1 is preferred to LEFT, so the agent oscillates between B1 and C1
    scenario = corridor(3, {0: 1}, start=1)
    sim = VacuumSimulation(scenario, SimpleReflexAgent(policy="fixed"), max_steps=50).run()
    assert not sim.metrics().complete
    assert sim.metrics().steps == 50
    assert (0, 0) not in sim.env.visited


def test_reflex_random_policy_is_reproducible():
    scenario = classic_two_room()
    runs = [
        actions(VacuumSimulation(scenario, SimpleReflexAgent(seed=4), max_steps=40).run())
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


# -- model based -----------------------------------------------------------------------------
def test_model_based_agent_solves_the_classic_world_and_stops():
    sim = VacuumSimulation(classic_two_room(), create_agent("model_based")).run()
    assert actions(sim) == [Action.SUCK, Action.RIGHT, Action.SUCK, Action.STOP]
    metrics = sim.metrics()
    assert metrics.complete and metrics.agent_declared_done


def test_model_based_agent_remembers_visited_rooms():
    sim = VacuumSimulation(corridor(5, {4: 1}), create_agent("model_based")).run()
    assert sim.metrics().complete
    assert sim.metrics().wasted_cleaning_actions == 0
    assert all(sim.agent.model.confirmed_clean((0, col)) for col in range(5))


# -- goal based ------------------------------------------------------------------------------
def test_goal_based_agent_takes_the_shortest_route_to_known_dirt():
    scenario = VacuumScenario("g", GridLayout(rows=3, cols=3), (0, 0), sensor="full").with_dirt(
        {(2, 2): 1}
    )
    sim = VacuumSimulation(scenario, create_agent("goal_based")).run()
    assert sim.metrics().movements == 4  # Manhattan distance from A1 to C3
    assert actions(sim)[-2:] == [Action.SUCK, Action.STOP]


def test_goal_based_agent_replans_after_the_environment_changes():
    scenario = VacuumScenario("g", GridLayout(rows=3, cols=3), (0, 0), sensor="full").with_dirt(
        {(0, 2): 1}
    )
    sim = VacuumSimulation(scenario, create_agent("goal_based"))
    sim.step()
    sim.env.add_obstacle((0, 2) if sim.env.position == (0, 1) else (0, 1))
    sim.env.add_dirt((2, 0))
    sim.run()
    assert sim.metrics().complete
    assert sim.agent.replans >= 2


def test_goal_based_agent_declares_done_when_remaining_rooms_are_unreachable():
    sim = VacuumSimulation(office_floor(), create_agent("goal_based")).run()
    metrics = sim.metrics()
    assert metrics.accessible_rooms < metrics.total_rooms
    assert metrics.complete and metrics.agent_declared_done


# -- utility based ---------------------------------------------------------------------------
def test_utility_agent_skips_dirt_that_is_not_worth_the_energy():
    scenario = corridor(12, {11: 1}, sensor="full")
    frugal = UtilityWeights(cleaning=5.0, remaining=0.0, energy=2.0, movement=2.0)
    sim = VacuumSimulation(scenario, UtilityBasedAgent(weights=frugal)).run()
    assert actions(sim) == [Action.STOP]
    keen = VacuumSimulation(scenario, UtilityBasedAgent()).run()
    assert keen.metrics().complete


def test_utility_weights_express_how_far_dirt_is_worth_a_detour():
    profiles = {name: w.worthwhile_detour() for name, w in WEIGHT_PROFILES.items()}
    assert profiles["Thorough"] > profiles["Balanced"] > profiles["Energy saver"]


def test_utility_candidates_report_scores():
    env = VacuumEnvironment(corridor(3, {2: 1}, sensor="full"))
    decision = UtilityBasedAgent().act(env.sense())
    assert decision.action is Action.RIGHT
    selected = [c for c in decision.candidates if c.selected]
    assert len(selected) == 1
    assert selected[0].score == max(c.score for c in decision.candidates)


# -- learning agent and registry -------------------------------------------------------------
def test_untrained_learning_agent_still_stops_when_its_map_is_clean():
    env = VacuumEnvironment(VacuumScenario("one", GridLayout(rows=1, cols=1), (0, 0)))
    agent = LearningAgent(QTable(), LocalFeatureEncoder())
    assert agent.act(env.sense()).action is Action.STOP


def test_learning_agent_exploits_its_table():
    env = VacuumEnvironment(corridor(3, {0: 1}))
    encoder, table = LocalFeatureEncoder(), QTable()
    agent = LearningAgent(table, encoder)
    percept = env.sense()
    agent.perceive(percept)
    state = encoder.encode(percept, agent.model)
    table.update(state, Action.SUCK, 10.0, state, [], alpha=1.0, gamma=0.0, terminal=True)
    assert agent.decide(percept).action is Action.SUCK


def test_registry_builds_every_architecture(local_policy):
    names = {
        kind: create_agent(kind, policy=local_policy).name for kind in AGENT_TYPES
    }
    assert len(set(names.values())) == 5
    with pytest.raises(ConfigurationError):
        create_agent("learning")
    with pytest.raises(ConfigurationError):
        create_agent("psychic")


@pytest.mark.parametrize("kind", AGENT_TYPES)
def test_every_decision_is_explained(kind, local_policy):
    sim = VacuumSimulation(classic_two_room(), create_agent(kind, policy=local_policy))
    record = sim.step()
    decision = record.decision
    assert decision.action is Action.SUCK
    for text in (
        decision.observation,
        decision.knowledge,
        decision.objective,
        decision.reason,
        decision.next_consideration,
    ):
        assert text.strip()
