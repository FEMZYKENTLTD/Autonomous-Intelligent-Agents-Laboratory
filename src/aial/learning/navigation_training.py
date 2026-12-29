"""Q-learning for destination search: learn a route without planning with the map.

State = current location, actions = open connections, reward = -cost of the
connection travelled plus a bonus on reaching the destination. With gamma = 1
and an absorbing destination, the optimal action values are
``bonus - (cheapest remaining cost)``, so a converged greedy policy follows a
cheapest route. The result is checked against uniform-cost search.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

from aial.algorithms.search import ucs
from aial.core.exceptions import ConfigurationError
from aial.environments.graph import LocationGraph
from aial.learning.q_learning import QTable, epsilon_greedy, linear_epsilon


@dataclass(frozen=True)
class NavigationConfig:
    episodes: int = 800
    alpha: float = 0.5
    gamma: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.7
    goal_reward: float = 1000.0
    max_steps: int = 200
    seed: int = 3
    evaluate_every: int = 25

    def __post_init__(self) -> None:
        if self.episodes < 1 or self.max_steps < 1:
            raise ConfigurationError("episodes and max_steps must be positive")
        if not 0 < self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ConfigurationError("alpha must be in (0, 1] and gamma in [0, 1]")


@dataclass
class NavigationTraining:
    start: str
    goal: str
    table: QTable
    config: NavigationConfig
    episode_costs: list[float] = field(default_factory=list)  # cost travelled per episode
    episode_reached: list[bool] = field(default_factory=list)
    checkpoints: list[tuple[int, float | None]] = field(default_factory=list)  # greedy cost
    optimal_cost: float | None = None
    greedy_path: list[str] | None = None  # route of the final greedy policy


def greedy_route(
    graph: LocationGraph, table: QTable, start: str, goal: str, max_steps: int = 200
) -> list[str] | None:
    """Follow the highest learned values; None if it loops or gets stuck."""
    path = [start]
    seen = {start}
    node = start
    while node != goal and len(path) <= max_steps:
        actions = [n for n, _ in graph.neighbors(node)]
        if not actions:
            return None
        node = table.best_actions(node, actions)[0]  # deterministic tie-break
        if node in seen:
            return None
        seen.add(node)
        path.append(node)
    return path if node == goal else None


def train_navigation(
    graph: LocationGraph,
    start: str,
    goal: str,
    config: NavigationConfig | None = None,
    progress: Callable[[float], None] | None = None,
) -> NavigationTraining:
    config = config or NavigationConfig()
    optimum = ucs(graph, start, goal, record_trace=False)
    if not optimum.found:
        raise ConfigurationError(optimum.message)
    table = QTable()
    rng = random.Random(f"navigation:{config.seed}")
    training = NavigationTraining(start, goal, table, config, optimal_cost=optimum.cost)

    def greedy_cost() -> float | None:
        route = greedy_route(graph, table, start, goal)
        return None if route is None else graph.path_cost(route)

    training.checkpoints.append((0, greedy_cost()))
    for episode in range(1, config.episodes + 1):
        epsilon = linear_epsilon(
            episode - 1,
            config.episodes,
            config.epsilon_start,
            config.epsilon_end,
            config.epsilon_decay,
        )
        node, travelled = start, 0.0
        for _ in range(config.max_steps):
            if node == goal:
                break
            actions = [n for n, _ in graph.neighbors(node)]
            if not actions:
                break
            nxt, _ = epsilon_greedy(table, node, actions, epsilon, rng)
            cost = graph.edge_cost(node, nxt)
            travelled += cost
            terminal = nxt == goal
            reward = -cost + (config.goal_reward if terminal else 0.0)
            next_actions = [n for n, _ in graph.neighbors(nxt)]
            table.update(
                node,
                nxt,
                reward,
                nxt,
                next_actions,
                alpha=config.alpha,
                gamma=config.gamma,
                terminal=terminal,
            )
            node = nxt
        training.episode_costs.append(travelled)
        training.episode_reached.append(node == goal)
        if episode % config.evaluate_every == 0 or episode == config.episodes:
            training.checkpoints.append((episode, greedy_cost()))
        if progress and (episode % 50 == 0 or episode == config.episodes):
            progress(episode / config.episodes)
    training.greedy_path = greedy_route(graph, table, start, goal)
    return training
