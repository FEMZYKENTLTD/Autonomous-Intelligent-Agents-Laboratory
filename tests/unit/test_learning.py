"""Q-learning, training and the supervised imitation experiment."""

import random

import pytest

from aial.analytics.benchmark import random_suite
from aial.environments.maps import campus_map, teaching_graph
from aial.environments.scenarios import classic_two_room, studio_3x3
from aial.learning.imitation import train_imitation
from aial.learning.navigation_training import NavigationConfig, train_navigation
from aial.learning.q_learning import QTable, epsilon_greedy, linear_epsilon
from aial.learning.vacuum_training import TrainingConfig, optimal_cost, train_exact_policy
from aial.vacuum.simulation import VacuumSimulation


def test_q_update_matches_the_watkins_rule():
    table = QTable()
    table.update("s2", "a", 5.0, "end", [], alpha=1.0, gamma=0.9, terminal=True)
    error = table.update("s1", "a", 10.0, "s2", ["a", "b"], alpha=0.5, gamma=0.9, terminal=False)
    assert error == pytest.approx(10 + 0.9 * 5 - 0)
    assert table.value("s1", "a") == pytest.approx(0.5 * 14.5)
    assert table.value("s1", "b") == 0
    assert table.updates == 2 and len(table) == 2 and table.entries() == 2


def test_terminal_transitions_ignore_future_value():
    table = QTable()
    table.update("next", "a", 100.0, "x", [], alpha=1.0, gamma=1.0, terminal=True)
    table.update("s", "a", 1.0, "next", ["a"], alpha=1.0, gamma=1.0, terminal=True)
    assert table.value("s", "a") == 1.0


def test_epsilon_greedy_exploits_or_explores():
    table, rng = QTable(), random.Random(0)
    table.update("s", "b", 1.0, "s", [], alpha=1.0, gamma=0.0, terminal=True)
    assert epsilon_greedy(table, "s", ["a", "b"], 0.0, rng) == ("b", False)
    assert epsilon_greedy(table, "s", ["a", "b"], 1.0, rng)[1] is True
    ties = {epsilon_greedy(table, "new", ["a", "b"], 0.0, rng)[0] for _ in range(50)}
    assert ties == {"a", "b"}
    with pytest.raises(ValueError):
        epsilon_greedy(table, "s", [], 0.0, rng)


def test_epsilon_is_annealed_linearly():
    assert linear_epsilon(0, 100, 1.0, 0.1, 0.5) == 1.0
    assert linear_epsilon(25, 100, 1.0, 0.1, 0.5) == pytest.approx(0.55)
    assert linear_epsilon(90, 100, 1.0, 0.1, 0.5) == pytest.approx(0.1)


def test_training_improves_on_the_untrained_agent():
    policy = train_exact_policy(studio_3x3(), TrainingConfig(episodes=1500, seed=7))
    before, after = policy.before_after()
    assert after.completion_rate > before.completion_rate
    assert after.completion_rate >= 0.95
    assert after.mean_steps < before.mean_steps / 2


def test_training_is_reproducible_for_a_fixed_seed():
    config = TrainingConfig(episodes=200, seed=3)
    first = train_exact_policy(classic_two_room(), config)
    second = train_exact_policy(classic_two_room(), config)
    assert first.table.snapshot() == second.table.snapshot()


def test_trained_agent_solves_the_classic_world_optimally():
    scenario = classic_two_room()
    policy = train_exact_policy(scenario, TrainingConfig(episodes=500, seed=1))
    sim = VacuumSimulation(scenario, policy.make_agent()).run()
    assert sim.metrics().steps == optimal_cost(scenario) == 3
    assert sim.metrics().agent_declared_done


def test_optimal_cost_counts_visits_and_cleaning():
    assert optimal_cost(classic_two_room(), "energy") == 5  # one move and two SUCKs
    with pytest.raises(ValueError):
        optimal_cost(classic_two_room(), "time")


@pytest.mark.parametrize(
    ("graph", "start", "goal"),
    [(campus_map(), "Main Gate", "Innovation Hub"), (teaching_graph(), None, None)],
)
def test_route_q_learning_finds_an_optimal_route(graph, start, goal):
    start = start or graph.nodes[0]
    goal = goal or graph.nodes[-1]
    training = train_navigation(graph, start, goal, NavigationConfig(episodes=800, seed=3))
    assert training.greedy_path[0] == start and training.greedy_path[-1] == goal
    assert graph.path_cost(training.greedy_path) == pytest.approx(training.optimal_cost)


def test_imitation_learns_the_goal_based_teacher():
    training, testing = random_suite(30), random_suite(10, seed=900_000)
    result = train_imitation(training, testing, include_guidance=True)
    assert result.test_accuracy > 0.95
    assert result.learner_completion == result.teacher_completion == 1.0
    assert result.rules.strip()
