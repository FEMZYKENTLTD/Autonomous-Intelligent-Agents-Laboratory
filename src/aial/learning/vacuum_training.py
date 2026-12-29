"""Training and evaluating the Q-learning vacuum agent.

Reward model (the *critic*), documented here because it defines what is learned:

==================================================  ======
event                                               reward
==================================================  ======
SUCK removes a dirt unit                            +10
SUCK in a clean room (wasted energy)                -2
move into a room                                    -(floor energy cost)
bump into a wall or obstacle                        -5
a room becomes confirmed clean for the first time   +2
all reachable rooms confirmed clean (episode ends)  +20
==================================================  ======

Each training episode re-draws the dirt at random, so the agent must learn a
behaviour that works for any dirt distribution rather than memorise one route.
Hitting the step limit truncates an episode without treating it as terminal.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from heapq import heappop, heappush

from aial.agents.learning_agent import LearningAgent
from aial.agents.model import WorldModel
from aial.core.actions import Action, Position, default_label
from aial.core.decision import ActionResult
from aial.core.exceptions import ConfigurationError
from aial.environments.scenarios import random_scenario
from aial.environments.vacuum_world import SUCK_ENERGY, VacuumEnvironment, VacuumScenario
from aial.learning.encoders import (
    VACUUM_ACTIONS,
    ExactLayoutEncoder,
    LocalFeatureEncoder,
    StateEncoder,
)
from aial.learning.q_learning import QTable, epsilon_greedy, linear_epsilon


@dataclass(frozen=True)
class RewardModel:
    clean_dirt: float = 10.0
    wasted_suck: float = -2.0
    move_per_energy: float = -1.0
    bump: float = -5.0
    new_clean_room: float = 2.0
    completion: float = 20.0

    def reward(self, result: ActionResult, newly_clean: int, completed: bool) -> float:
        total = self.new_clean_room * newly_clean
        if result.action is Action.SUCK:
            total += self.clean_dirt * result.dirt_removed if result.dirt_removed else (
                self.wasted_suck
            )
        elif result.action.is_move:
            total += self.bump if result.bumped else self.move_per_energy * result.energy
        if completed:
            total += self.completion
        return total


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 3000
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.7  # fraction of episodes over which epsilon anneals
    max_steps: int = 120
    dirt_probability: float = 0.5
    seed: int = 7
    evaluate_every: int = 100
    evaluation_episodes: int = 40

    def __post_init__(self) -> None:
        if self.episodes < 1 or self.max_steps < 1:
            raise ConfigurationError("episodes and max_steps must be positive")
        if not 0 < self.alpha <= 1:
            raise ConfigurationError("alpha (learning rate) must be in (0, 1]")
        if not 0 <= self.gamma <= 1:
            raise ConfigurationError("gamma (discount factor) must be in [0, 1]")
        if not (0 <= self.epsilon_end <= self.epsilon_start <= 1):
            raise ConfigurationError("epsilon values must satisfy 0 <= end <= start <= 1")
        if not 0 < self.epsilon_decay <= 1:
            raise ConfigurationError("epsilon_decay must be in (0, 1]")
        if not 0 <= self.dirt_probability <= 1:
            raise ConfigurationError("dirt_probability must be between 0 and 1")


@dataclass(frozen=True)
class EpisodeStats:
    episode: int
    reward: float
    steps: int
    energy: float
    completed: bool
    epsilon: float


@dataclass(frozen=True)
class Evaluation:
    episode: int
    completion_rate: float
    mean_reward: float
    mean_steps: float
    mean_energy: float
    steps_when_completed: float | None


@dataclass
class TrainingHistory:
    episodes: list[EpisodeStats] = field(default_factory=list)
    evaluations: list[Evaluation] = field(default_factory=list)
    seconds: float = 0.0


EncoderFactory = Callable[[VacuumScenario], StateEncoder]
ScenarioSource = Callable[[int, random.Random], VacuumScenario]


def run_episode(
    table: QTable,
    scenario: VacuumScenario,
    encoder: StateEncoder,
    *,
    epsilon: float,
    rng: random.Random,
    max_steps: int,
    rewards: RewardModel,
    learn: bool,
    alpha: float = 0.2,
    gamma: float = 0.95,
    episode: int = 0,
) -> EpisodeStats:
    """Run one episode, updating ``table`` in place when ``learn`` is true."""
    env = VacuumEnvironment(scenario)
    model = WorldModel()
    percept = env.sense()
    model.update(percept)
    done = not model.reachable_attention()
    state = encoder.encode(percept, model)
    clean = {p for p in model.cells if model.confirmed_clean(p)}
    total_reward = 0.0
    steps = 0
    while not done and steps < max_steps:
        action, _ = epsilon_greedy(table, state, VACUUM_ACTIONS, epsilon, rng)
        result = env.execute(action)
        steps += 1
        percept = env.sense()
        model.update(percept)
        newly = [p for p in model.cells if p not in clean and model.confirmed_clean(p)]
        clean.update(newly)
        done = not model.reachable_attention()
        reward = rewards.reward(result, len(newly), done)
        next_state = encoder.encode(percept, model)
        if learn:
            table.update(
                state,
                action,
                reward,
                next_state,
                VACUUM_ACTIONS,
                alpha=alpha,
                gamma=gamma,
                terminal=done,
            )
        total_reward += reward
        state = next_state
        if not result.success and not result.bumped:
            break  # battery exhausted
    return EpisodeStats(episode, total_reward, steps, env.energy_used, done, epsilon)


def evaluate(
    table: QTable,
    scenarios: Sequence[VacuumScenario],
    encoder_for: EncoderFactory,
    *,
    max_steps: int,
    rewards: RewardModel | None = None,
    seed: int = 12345,
    episode: int = 0,
) -> Evaluation:
    """Greedy (epsilon = 0) performance on fixed scenarios, without learning."""
    rewards = rewards or RewardModel()
    stats = [
        run_episode(
            table,
            scenario,
            encoder_for(scenario),
            epsilon=0.0,
            rng=random.Random(f"eval:{seed}:{i}"),
            max_steps=max_steps,
            rewards=rewards,
            learn=False,
        )
        for i, scenario in enumerate(scenarios)
    ]
    n = len(stats)
    finished = [s.steps for s in stats if s.completed]
    return Evaluation(
        episode=episode,
        completion_rate=len(finished) / n,
        mean_reward=sum(s.reward for s in stats) / n,
        mean_steps=sum(s.steps for s in stats) / n,
        mean_energy=sum(s.energy for s in stats) / n,
        steps_when_completed=sum(finished) / len(finished) if finished else None,
    )


def random_dirt(
    scenario: VacuumScenario, rng: random.Random, probability: float
) -> VacuumScenario:
    """The same building with freshly drawn dirt (at least one dirty room)."""
    rooms = sorted(scenario.layout.reachable_from(scenario.start))
    top = max((level for _, level in scenario.dirt), default=1)
    dirt = {room: rng.randint(1, top) for room in rooms if rng.random() < probability}
    if not dirt and probability > 0:
        dirt = {rng.choice(rooms): 1}
    return scenario.with_dirt(dirt)


def train(
    scenario_source: ScenarioSource,
    encoder_for: EncoderFactory,
    evaluation_scenarios: Sequence[VacuumScenario],
    config: TrainingConfig,
    rewards: RewardModel | None = None,
    progress: Callable[[float], None] | None = None,
) -> tuple[QTable, TrainingHistory]:
    rewards = rewards or RewardModel()
    table = QTable()
    history = TrainingHistory()
    scenario_rng = random.Random(f"train-scenarios:{config.seed}")
    action_rng = random.Random(f"train-actions:{config.seed}")
    started = time.perf_counter()

    def checkpoint(episode: int) -> None:
        history.evaluations.append(
            evaluate(
                table,
                evaluation_scenarios,
                encoder_for,
                max_steps=config.max_steps,
                rewards=rewards,
                episode=episode,
            )
        )

    checkpoint(0)  # performance before any learning
    for episode in range(1, config.episodes + 1):
        scenario = scenario_source(episode, scenario_rng)
        epsilon = linear_epsilon(
            episode - 1,
            config.episodes,
            config.epsilon_start,
            config.epsilon_end,
            config.epsilon_decay,
        )
        history.episodes.append(
            run_episode(
                table,
                scenario,
                encoder_for(scenario),
                epsilon=epsilon,
                rng=action_rng,
                max_steps=config.max_steps,
                rewards=rewards,
                learn=True,
                alpha=config.alpha,
                gamma=config.gamma,
                episode=episode,
            )
        )
        if config.evaluate_every and episode % config.evaluate_every == 0:
            checkpoint(episode)
        if progress and (episode % 50 == 0 or episode == config.episodes):
            progress(episode / config.episodes)
    if not history.evaluations or history.evaluations[-1].episode != config.episodes:
        checkpoint(config.episodes)
    history.seconds = time.perf_counter() - started
    return table, history


@dataclass
class LearnedPolicy:
    """A trained Q-table together with everything needed to reuse it."""

    table: QTable
    representation: str  # "exact" or "local"
    config: TrainingConfig
    history: TrainingHistory
    evaluation_scenarios: list[VacuumScenario]
    training_scenario: VacuumScenario | None = None

    def encoder_for(
        self, scenario: VacuumScenario, labeler: Callable[[Position], str] | None = None
    ) -> StateEncoder:
        if self.representation == "exact":
            base = self.training_scenario
            assert base is not None
            return ExactLayoutEncoder(base.layout, base.start, labeler or base.layout.label)
        return LocalFeatureEncoder(labeler or scenario.layout.label)

    def supports(self, scenario: VacuumScenario) -> bool:
        """Exact-state tables only apply to the building they were trained on."""
        if self.representation != "exact":
            return True
        base = self.training_scenario
        assert base is not None
        return (
            scenario.layout == base.layout
            and scenario.start == base.start
            and scenario.sensor == base.sensor
        )

    def make_agent(
        self, labeler: Callable[[Position], str] = default_label, seed: int = 0
    ) -> LearningAgent:
        if self.representation == "exact":
            assert self.training_scenario is not None
            encoder = self.encoder_for(self.training_scenario, labeler)
        else:
            encoder = LocalFeatureEncoder(labeler)
        note = (
            f"{self.config.episodes:,} episodes, {self.table.updates:,} Q-updates, "
            f"{encoder.title.lower()}"
        )
        return LearningAgent(
            self.table, encoder, seed=seed, labeler=labeler, training_note=note
        )

    def before_after(self) -> tuple[Evaluation, Evaluation]:
        return self.history.evaluations[0], self.history.evaluations[-1]

    def summary(self) -> dict:
        before, after = self.before_after()
        return {
            "representation": self.representation,
            "states": len(self.table),
            "q_values": self.table.entries(),
            "q_updates": self.table.updates,
            "training_seconds": round(self.history.seconds, 2),
            "before": asdict(before),
            "after": asdict(after),
            "config": asdict(self.config),
        }


def train_exact_policy(
    scenario: VacuumScenario,
    config: TrainingConfig | None = None,
    progress: Callable[[float], None] | None = None,
) -> LearnedPolicy:
    """Train on one building with random dirt each episode (exact state)."""
    config = config or TrainingConfig()
    encoder = ExactLayoutEncoder(scenario.layout, scenario.start)
    evaluation_rng = random.Random(f"held-out:{config.seed}")
    held_out = [
        random_dirt(scenario, evaluation_rng, config.dirt_probability)
        for _ in range(config.evaluation_episodes)
    ]
    table, history = train(
        lambda _, rng: random_dirt(scenario, rng, config.dirt_probability),
        lambda _: encoder,
        held_out,
        config,
        progress=progress,
    )
    return LearnedPolicy(table, "exact", config, history, held_out, scenario)


TRAINING_SIZES: tuple[tuple[int, int], ...] = ((3, 4), (4, 4), (5, 5), (4, 6))
TRAINING_SEED_BASE = 100_000
HELD_OUT_SEED_BASE = 900_000


def _random_building(seed: int, dirt_probability: float, sensor: str) -> VacuumScenario:
    rows, cols = TRAINING_SIZES[seed % len(TRAINING_SIZES)]
    return random_scenario(
        rows,
        cols,
        obstacle_density=0.2,
        dirt_density=dirt_probability,
        carpet_density=0.15,
        seed=seed,
        sensor=sensor,
    )


def train_local_policy(
    config: TrainingConfig | None = None,
    sensor: str = "local",
    progress: Callable[[float], None] | None = None,
) -> LearnedPolicy:
    """Train on random buildings; evaluate on buildings never seen in training."""
    config = config or TrainingConfig(episodes=1500, max_steps=150)
    held_out = [
        _random_building(
            HELD_OUT_SEED_BASE + config.seed * 1000 + i, config.dirt_probability, sensor
        )
        for i in range(config.evaluation_episodes)
    ]
    table, history = train(
        lambda episode, _: _random_building(
            TRAINING_SEED_BASE + config.seed * 10_000 + episode, config.dirt_probability, sensor
        ),
        lambda scenario: LocalFeatureEncoder(scenario.layout.label),
        held_out,
        config,
        progress=progress,
    )
    return LearnedPolicy(table, "local", config, history, held_out, None)


def optimal_cost(scenario: VacuumScenario, weight: str = "steps") -> float:
    """Cheapest way to visit every reachable room and remove all its dirt.

    This is the benchmark for an agent that does not know where dirt is: it must
    enter every room, plus one SUCK per dirt unit. ``weight="steps"`` counts
    actions, ``weight="energy"`` counts battery units. Solved exactly by
    Dijkstra's algorithm over (room, set of visited rooms) states.
    """
    if weight not in ("steps", "energy"):
        raise ValueError("weight must be 'steps' or 'energy'")
    layout = scenario.layout
    rooms = sorted(layout.reachable_from(scenario.start))
    if len(rooms) > 16:
        raise ConfigurationError("the exact benchmark is limited to 16 rooms")
    index = {room: i for i, room in enumerate(rooms)}
    everything = (1 << len(rooms)) - 1
    start = (scenario.start, 1 << index[scenario.start])
    best = {start: 0.0}
    queue: list[tuple[float, Position, int]] = [(0.0, *start)]
    dirt_units = sum(level for room, level in scenario.dirt if room in index)
    suck = dirt_units * (SUCK_ENERGY if weight == "energy" else 1.0)
    while queue:
        cost, room, mask = heappop(queue)
        if mask == everything:
            return cost + suck
        if cost > best[(room, mask)]:
            continue
        for _, nxt in layout.neighbors(room):
            step = layout.move_cost(nxt) if weight == "energy" else 1.0
            key = (nxt, mask | 1 << index[nxt])
            if cost + step < best.get(key, float("inf")):
                best[key] = cost + step
                heappush(queue, (cost + step, *key))
    raise ConfigurationError("some rooms cannot be visited")  # pragma: no cover
