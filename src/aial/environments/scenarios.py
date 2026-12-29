"""Vacuum-world scenario presets, random generation and JSON persistence."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

from aial.core.exceptions import ConfigurationError
from aial.environments.grid import GridLayout, parse_reference
from aial.environments.vacuum_world import MAX_DIRT_LEVEL, VacuumScenario


def _cells(*references: str) -> frozenset:
    return frozenset(parse_reference(r) for r in references)


def _walls(*pairs: tuple[str, str]) -> frozenset:
    return frozenset(_cells(a, b) for a, b in pairs)


def _dirt(levels: dict[str, int]) -> dict:
    return {parse_reference(ref): level for ref, level in levels.items()}


def classic_two_room() -> VacuumScenario:
    """Russell and Norvig's two-location vacuum world (rooms A and B)."""
    layout = GridLayout(1, 2, names=(((0, 0), "A"), ((0, 1), "B")))
    return VacuumScenario(
        name="Classic two-room world",
        description="The textbook vacuum world: two connected rooms A and B, both dirty.",
        layout=layout,
        start=(0, 0),
    ).with_dirt({(0, 0): 1, (0, 1): 1})


def studio_3x3() -> VacuumScenario:
    layout = GridLayout(3, 3, obstacles=_cells("B2"), carpets=_cells("C3"))
    return VacuumScenario(
        name="Studio flat (3x3)",
        description="Eight rooms around a central pillar; small enough for exact Q-learning.",
        layout=layout,
        start=parse_reference("A1"),
    ).with_dirt(_dirt({"C1": 1, "A3": 1, "C3": 1}))


def apartment() -> VacuumScenario:
    layout = GridLayout(
        4,
        6,
        obstacles=_cells("A1", "D1", "B4", "F4"),
        carpets=_cells("E2", "F2", "E3", "F3"),
        walls=_walls(
            ("A2", "A3"),
            ("B2", "B3"),
            ("B1", "C1"),
            ("B4", "C4"),
            ("D1", "E1"),
            ("D4", "E4"),
        ),
    )
    return VacuumScenario(
        name="Apartment (4x6)",
        description="Bedroom, kitchen, hallway and a carpeted living room joined by doorways.",
        layout=layout,
        start=parse_reference("C1"),
    ).with_dirt(
        _dirt({"B1": 1, "A2": 1, "A4": 1, "C3": 1, "D4": 1, "E1": 1, "F2": 2, "E3": 1, "F1": 1})
    )


def office_floor() -> VacuumScenario:
    layout = GridLayout(
        6,
        8,
        obstacles=_cells("B2", "C2", "F1", "G2", "H2", "B5", "C5", "E4", "E5", "G4"),
        carpets=_cells("F4", "F5", "G5", "H5", "F6", "G6", "H6", "H4"),
        walls=_walls(("D1", "E1"), ("D2", "E2"), ("D4", "E4"), ("D5", "E5"), ("D6", "E6")),
    )
    return VacuumScenario(
        name="Office floor (6x8)",
        description=(
            "Desks, a meeting room with carpet, and a locked server room (G1, H1) that no "
            "agent can reach."
        ),
        layout=layout,
        start=parse_reference("A1"),
    ).with_dirt(
        _dirt(
            {
                "D1": 1,
                "A3": 1,
                "C4": 1,
                "A6": 2,
                "D6": 1,
                "E2": 1,
                "H3": 1,
                "G5": 2,
                "F6": 1,
                "H1": 1,
            }
        )
    )


def corridor_maze() -> VacuumScenario:
    layout = GridLayout(5, 5, obstacles=_cells("D1", "A2", "B2", "D2", "B4", "C4", "D4", "D5"))
    return VacuumScenario(
        name="Corridor maze (5x5)",
        description="Narrow corridors with dead ends; rewards memory and planning.",
        layout=layout,
        start=parse_reference("A1"),
    ).with_dirt(_dirt({"E1": 1, "E5": 1, "C5": 1, "C1": 1, "A4": 1}))


PRESETS: dict[str, Callable[[], VacuumScenario]] = {
    "classic": classic_two_room,
    "studio": studio_3x3,
    "apartment": apartment,
    "office": office_floor,
    "maze": corridor_maze,
}


def preset(key: str) -> VacuumScenario:
    try:
        return PRESETS[key]()
    except KeyError:
        raise ConfigurationError(f"unknown preset {key!r}; choose from {sorted(PRESETS)}") from None


def random_scenario(
    rows: int,
    cols: int,
    *,
    obstacle_density: float = 0.15,
    dirt_density: float = 0.4,
    carpet_density: float = 0.0,
    max_dirt_level: int = 1,
    seed: int = 0,
    sensor: str = "local",
    dirt_spawn_rate: float = 0.0,
    connected: bool = True,
) -> VacuumScenario:
    """Generate a reproducible random building.

    With ``connected=True`` obstacles are re-sampled until every free room can be
    reached from the start; if that proves impossible the obstacle count is
    reduced. With ``connected=False`` some rooms may be inaccessible.
    """
    for name, value in (
        ("obstacle_density", obstacle_density),
        ("dirt_density", dirt_density),
        ("carpet_density", carpet_density),
    ):
        if not 0.0 <= value <= 1.0:
            raise ConfigurationError(f"{name} must be between 0 and 1")
    if not 1 <= max_dirt_level <= MAX_DIRT_LEVEL:
        raise ConfigurationError(f"max_dirt_level must be 1..{MAX_DIRT_LEVEL}")

    rng = random.Random(f"layout:{seed}:{rows}x{cols}")
    every = [(r, c) for r in range(rows) for c in range(cols)]
    start = rng.choice(every)
    others = [cell for cell in every if cell != start]
    count = min(len(others), int(round(obstacle_density * len(every))))

    layout = None
    while layout is None:
        for _ in range(200):
            candidate = GridLayout(rows, cols, obstacles=frozenset(rng.sample(others, count)))
            if not connected or len(candidate.reachable_from(start)) == len(candidate.free_cells):
                layout = candidate
                break
        else:
            count -= 1  # too crowded to stay connected

    free = list(layout.free_cells)
    carpets = frozenset(rng.sample(free, int(round(carpet_density * len(free)))))
    layout = GridLayout(rows, cols, obstacles=layout.obstacles, carpets=carpets)
    dirt = {cell: rng.randint(1, max_dirt_level) for cell in free if rng.random() < dirt_density}
    if dirt_density > 0 and not dirt:
        dirt = {rng.choice(free): 1}
    return VacuumScenario(
        name=f"Random {rows}x{cols} (seed {seed})",
        description="Randomly generated building.",
        layout=layout,
        start=start,
        sensor=sensor,
        dirt_spawn_rate=dirt_spawn_rate,
        seed=seed,
    ).with_dirt(dirt)


def save_scenario(scenario: VacuumScenario, path: str | Path) -> None:
    Path(path).write_text(json.dumps(scenario.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_scenario(path: str | Path) -> VacuumScenario:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"{path} is not valid JSON: {error}") from error
    return VacuumScenario.from_dict(data)
