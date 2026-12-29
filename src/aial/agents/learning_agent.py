"""Agent 5: the learning agent.

In the terms of Russell and Norvig:

* performance element - epsilon-greedy selection from the Q-table (this class);
* learning element    - the Q-learning update (:mod:`aial.learning.q_learning`);
* critic              - the reward model (:mod:`aial.learning.vacuum_training`);
* problem generator   - epsilon exploration during training.

The agent keeps a world model to construct its state, but *which action to take
in each state is learned from reward*, not hand-coded. Stopping is decided by a
goal test (no reachable room needs attention), not learned.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from aial.agents.describe import describe_percept
from aial.agents.model import WorldModel
from aial.core.actions import Action, Position, default_label
from aial.core.agent import Agent
from aial.core.decision import Candidate, Decision
from aial.core.percept import Percept
from aial.learning.encoders import VACUUM_ACTIONS, StateEncoder
from aial.learning.q_learning import QTable, epsilon_greedy


class LearningAgent(Agent):
    kind = "learning"
    name = "Learning Agent (Q-learning)"

    def __init__(
        self,
        table: QTable,
        encoder: StateEncoder,
        epsilon: float = 0.0,
        seed: int = 0,
        labeler: Callable[[Position], str] = default_label,
        training_note: str = "",
    ) -> None:
        super().__init__(labeler)
        self.table = table
        self.encoder = encoder
        self.epsilon = epsilon
        self.seed = seed
        self.training_note = training_note or (
            "untrained Q-table" if len(table) == 0 else f"{table.updates:,} Q-updates"
        )
        self.objective = "Maximise the long-run discounted reward learned from experience."
        self.reset()

    def reset(self) -> None:
        # Only episode memory is cleared; the learned Q-table is kept.
        self._model = WorldModel()
        self._rng = random.Random(f"learner:{self.seed}")
        self.last_state = None

    @property
    def model(self) -> WorldModel:
        return self._model

    def perceive(self, percept: Percept) -> None:
        self._model.update(percept, self.label)

    def decide(self, percept: Percept) -> Decision:
        model = self._model
        observation = describe_percept(percept, self.label)
        available = (*VACUUM_ACTIONS, Action.STOP)
        if not model.reachable_attention():
            return Decision(
                action=Action.STOP,
                rule="Goal test: no reachable room needs attention",
                observation=observation,
                knowledge=f"{len(model.cells)} rooms discovered; all reachable ones are clean.",
                objective=self.objective,
                available_actions=available,
                reason="The agent's own map shows nothing left to clean, so it halts.",
                next_consideration="Nothing further; the learned table is kept for next time.",
            )
        state = self.encoder.encode(percept, model)
        self.last_state = state
        values = self.table.values(state, VACUUM_ACTIONS)
        action, explored = epsilon_greedy(
            self.table, state, VACUUM_ACTIONS, self.epsilon, self._rng
        )
        seen = state in self.table
        if explored:
            rule = f"Explore (epsilon = {self.epsilon:.2f}): random action"
            reason = f"An exploratory step was drawn with probability {self.epsilon:.2f}."
        elif not seen:
            rule = "Unseen state: all Q-values are 0, choose at random"
            reason = "This state never occurred during training, so there is nothing to exploit."
        else:
            rule = "Exploit: take the action with the highest learned Q-value"
            reason = (
                f"Q(s, {action.value}) = {self.table.value(state, action):+.2f} is the highest "
                "learned value in this state."
            )
        candidates = [
            Candidate(
                label=a.value,
                action=a,
                score=round(v, 3),
                detail="learned Q-value",
                selected=a == action,
            )
            for a, v in zip(VACUUM_ACTIONS, values)
        ]
        visits = self.table.visits[state]
        return Decision(
            action=action,
            rule=rule,
            observation=observation,
            knowledge=(
                f"State: {self.encoder.describe(state)}. Updated {visits:,} times in training "
                f"({self.training_note})."
            ),
            objective=self.objective,
            available_actions=available,
            reason=reason,
            next_consideration=(
                "Encode the next percept into a new state and look up its learned values."
            ),
            candidates=candidates,
        )

    def internal_state(self) -> dict:
        state = self._model.summary(self.label)
        state.update(
            representation=self.encoder.title,
            states_in_table=len(self.table),
            q_updates=self.table.updates,
            epsilon=self.epsilon,
            current_state=None
            if self.last_state is None
            else self.encoder.describe(self.last_state),
        )
        return state
