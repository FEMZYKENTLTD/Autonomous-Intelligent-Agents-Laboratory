"""Create agents by name."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from aial.agents.goal_based import GoalBasedAgent
from aial.agents.learning_agent import LearningAgent
from aial.agents.model_based import ModelBasedReflexAgent
from aial.agents.simple_reflex import SimpleReflexAgent
from aial.agents.utility_based import UtilityBasedAgent, UtilityWeights
from aial.core.actions import Position, default_label
from aial.core.agent import Agent
from aial.core.exceptions import ConfigurationError

if TYPE_CHECKING:  # pragma: no cover
    from aial.learning.vacuum_training import LearnedPolicy

AGENT_TYPES: tuple[str, ...] = (
    SimpleReflexAgent.kind,
    ModelBasedReflexAgent.kind,
    GoalBasedAgent.kind,
    UtilityBasedAgent.kind,
    LearningAgent.kind,
)
AGENT_NAMES: dict[str, str] = {
    cls.kind: cls.name
    for cls in (
        SimpleReflexAgent,
        ModelBasedReflexAgent,
        GoalBasedAgent,
        UtilityBasedAgent,
        LearningAgent,
    )
}


def create_agent(
    kind: str,
    *,
    labeler: Callable[[Position], str] = default_label,
    seed: int = 0,
    reflex_policy: str = "random",
    weights: UtilityWeights | None = None,
    policy: LearnedPolicy | None = None,
) -> Agent:
    """Instantiate one of the five agents. The learning agent needs a trained ``policy``."""
    if kind == SimpleReflexAgent.kind:
        return SimpleReflexAgent(policy=reflex_policy, seed=seed, labeler=labeler)
    if kind == ModelBasedReflexAgent.kind:
        return ModelBasedReflexAgent(labeler=labeler)
    if kind == GoalBasedAgent.kind:
        return GoalBasedAgent(labeler=labeler)
    if kind == UtilityBasedAgent.kind:
        return UtilityBasedAgent(weights=weights, labeler=labeler)
    if kind == LearningAgent.kind:
        if policy is None:
            raise ConfigurationError("the learning agent needs a trained policy; train one first")
        return policy.make_agent(labeler=labeler, seed=seed)
    raise ConfigurationError(f"unknown agent type {kind!r}; choose from {AGENT_TYPES}")
