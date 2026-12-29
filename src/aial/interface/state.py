"""Session state and cached, deterministic computations shared by the views."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from aial.environments.vacuum_world import VacuumScenario
from aial.learning.vacuum_training import (
    LearnedPolicy,
    TrainingConfig,
    train_exact_policy,
    train_local_policy,
)

EXACT_CONFIG = TrainingConfig(episodes=4000)
LOCAL_CONFIG = TrainingConfig(episodes=1500, max_steps=150)


def get(key: str, default: Any) -> Any:
    """Session value, created from ``default`` (a value or a factory) on first use."""
    if key not in st.session_state:
        st.session_state[key] = default() if callable(default) else default
    return st.session_state[key]


@st.cache_resource(show_spinner="Training the Q-learning agent on random buildings (about 10 s)…")
def local_policy(sensor: str = "local") -> LearnedPolicy:
    return train_local_policy(LOCAL_CONFIG, sensor=sensor)


@st.cache_resource(show_spinner="Training the Q-learning agent on this building (about 10 s)…")
def _exact_policy(building: str) -> LearnedPolicy:
    scenario = VacuumScenario.from_dict(json.loads(building))
    return train_exact_policy(scenario, EXACT_CONFIG)


def exact_policy(scenario: VacuumScenario) -> LearnedPolicy:
    """Exact-state policy for ``scenario``'s building (dirt is redrawn during training)."""
    data = scenario.to_dict()
    data["dirt"] = {}
    data["name"] = "training building"
    data["description"] = ""
    data["dirt_spawn_rate"] = 0.0
    data["battery"] = None
    return _exact_policy(json.dumps(data, sort_keys=True))


def default_policy(scenario: VacuumScenario, representation: str) -> LearnedPolicy:
    if representation == "exact":
        return exact_policy(scenario)
    return local_policy(scenario.sensor)
