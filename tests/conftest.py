"""Shared fixtures and helpers."""

from __future__ import annotations

import pytest

from aial.environments.grid import GridLayout
from aial.environments.vacuum_world import VacuumScenario
from aial.learning.vacuum_training import LearnedPolicy, train_local_policy


def corridor(length: int, dirt: dict[int, int], *, start: int = 0, **kwargs) -> VacuumScenario:
    """A single row of rooms; ``dirt`` maps column index to dirt level."""
    scenario = VacuumScenario(
        name=f"corridor-{length}",
        layout=GridLayout(rows=1, cols=length),
        start=(0, start),
        **kwargs,
    )
    return scenario.with_dirt({(0, col): level for col, level in dirt.items()})


@pytest.fixture(scope="session")
def local_policy() -> LearnedPolicy:
    """The default local-feature Q-table (trained once per test session, a few seconds)."""
    return train_local_policy()
