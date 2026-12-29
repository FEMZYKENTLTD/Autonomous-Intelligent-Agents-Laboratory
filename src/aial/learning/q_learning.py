"""Tabular Q-learning (Watkins, 1989; Watkins & Dayan, 1992).

After taking action ``a`` in state ``s``, receiving reward ``r`` and reaching
state ``s'``, the table is updated as::

    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]

with ``max_a' Q(s', a')`` taken as 0 when ``s'`` is terminal. Action selection
is epsilon-greedy with random tie-breaking, so an untrained table behaves as a
uniform random walk rather than favouring whichever action is listed first.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Hashable, Sequence


class QTable:
    """A sparse table of action values; unseen state-action pairs are 0."""

    def __init__(self) -> None:
        self._values: dict[Hashable, dict[Hashable, float]] = {}
        self.visits: Counter[Hashable] = Counter()
        self.updates = 0

    def value(self, state: Hashable, action: Hashable) -> float:
        row = self._values.get(state)
        return 0.0 if row is None else row.get(action, 0.0)

    def values(self, state: Hashable, actions: Sequence[Hashable]) -> list[float]:
        row = self._values.get(state)
        if row is None:
            return [0.0] * len(actions)
        return [row.get(action, 0.0) for action in actions]

    def best_value(self, state: Hashable, actions: Sequence[Hashable]) -> float:
        return max(self.values(state, actions), default=0.0)

    def best_actions(self, state: Hashable, actions: Sequence[Hashable]) -> list:
        values = self.values(state, actions)
        best = max(values)
        return [action for action, value in zip(actions, values) if value == best]

    def update(
        self,
        state: Hashable,
        action: Hashable,
        reward: float,
        next_state: Hashable,
        next_actions: Sequence[Hashable],
        *,
        alpha: float,
        gamma: float,
        terminal: bool,
    ) -> float:
        """Apply one Q-learning update and return the temporal-difference error."""
        future = 0.0 if terminal else self.best_value(next_state, next_actions)
        old = self.value(state, action)
        td_error = reward + gamma * future - old
        self._values.setdefault(state, {})[action] = old + alpha * td_error
        self.visits[state] += 1
        self.updates += 1
        return td_error

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, state: Hashable) -> bool:
        return state in self._values

    def states(self) -> list[Hashable]:
        return list(self._values)

    def entries(self) -> int:
        """Number of stored state-action values."""
        return sum(len(row) for row in self._values.values())

    def snapshot(self) -> dict:
        return {state: dict(row) for state, row in self._values.items()}


def epsilon_greedy(
    table: QTable,
    state: Hashable,
    actions: Sequence[Hashable],
    epsilon: float,
    rng: random.Random,
) -> tuple[Hashable, bool]:
    """Pick an action; returns ``(action, explored)``."""
    if not actions:
        raise ValueError("there are no actions to choose from")
    if rng.random() < epsilon:
        return rng.choice(list(actions)), True
    return rng.choice(table.best_actions(state, actions)), False


def linear_epsilon(episode: int, episodes: int, start: float, end: float, decay: float) -> float:
    """Linearly anneal epsilon over the first ``decay`` fraction of training."""
    horizon = max(1.0, decay * episodes)
    fraction = min(1.0, episode / horizon)
    return start + (end - start) * fraction
