"""The vacuum-cleaner world (Practical Exercise 1).

The environment holds the ground truth. Agents never read it directly; they only
receive :class:`~aial.core.percept.Percept` objects from :meth:`VacuumEnvironment.sense`
and act through :meth:`VacuumEnvironment.execute`.

Energy model (battery units):

============================  =================================================
move into a hard-floor room   1.0
move into a carpeted room     2.0
bump into a wall/obstacle     1.0 (the move fails)
SUCK (removes one dirt unit)  2.0, also charged when the room is already clean
STOP                          0.0
============================  =================================================
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from aial.core.actions import Action, Position, default_label
from aial.core.decision import ActionResult
from aial.core.exceptions import ConfigurationError
from aial.core.percept import CellObservation, Percept
from aial.environments.grid import GridLayout, parse_reference

SENSOR_MODES: tuple[str, ...] = ("local", "adjacent", "full")
SUCK_ENERGY = 2.0
BUMP_ENERGY = 1.0
MAX_DIRT_LEVEL = 3


@dataclass(frozen=True)
class VacuumScenario:
    """An immutable initial configuration, shared by every agent under comparison."""

    name: str
    layout: GridLayout
    start: Position
    dirt: tuple[tuple[Position, int], ...] = ()
    sensor: str = "local"
    dirt_spawn_rate: float = 0.0
    seed: int = 0
    battery: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.layout.is_free(self.start):
            raise ConfigurationError("the start cell must be a free room inside the grid")
        if self.sensor not in SENSOR_MODES:
            raise ConfigurationError(f"sensor must be one of {SENSOR_MODES}")
        if not 0.0 <= self.dirt_spawn_rate <= 1.0:
            raise ConfigurationError("dirt_spawn_rate must be between 0 and 1")
        if self.battery is not None and self.battery <= 0:
            raise ConfigurationError("battery capacity must be positive")
        for cell, level in self.dirt:
            if not self.layout.is_free(cell):
                raise ConfigurationError(f"dirt placed outside a free room: {cell}")
            if not 1 <= level <= MAX_DIRT_LEVEL:
                raise ConfigurationError(f"dirt level must be 1..{MAX_DIRT_LEVEL}")

    @property
    def dirt_map(self) -> dict[Position, int]:
        return dict(self.dirt)

    def with_dirt(self, dirt: dict[Position, int]) -> VacuumScenario:
        items = tuple(sorted((cell, level) for cell, level in dirt.items() if level > 0))
        return replace(self, dirt=items)

    def to_dict(self) -> dict:
        ref = default_label
        return {
            "name": self.name,
            "description": self.description,
            "layout": self.layout.to_dict(),
            "start": ref(self.start),
            "dirt": {ref(cell): level for cell, level in self.dirt},
            "sensor": self.sensor,
            "dirt_spawn_rate": self.dirt_spawn_rate,
            "seed": self.seed,
            "battery": self.battery,
        }

    @classmethod
    def from_dict(cls, data: dict) -> VacuumScenario:
        try:
            scenario = cls(
                name=str(data.get("name", "custom")),
                description=str(data.get("description", "")),
                layout=GridLayout.from_dict(data["layout"]),
                start=parse_reference(data["start"]),
                sensor=str(data.get("sensor", "local")),
                dirt_spawn_rate=float(data.get("dirt_spawn_rate", 0.0)),
                seed=int(data.get("seed", 0)),
                battery=None if data.get("battery") is None else float(data["battery"]),
            )
            return scenario.with_dirt(
                {parse_reference(k): int(v) for k, v in data.get("dirt", {}).items()}
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            if isinstance(error, ConfigurationError):
                raise
            raise ConfigurationError(f"invalid scenario data: {error}") from error


class VacuumEnvironment:
    """Mutable, episodic state of one vacuum-cleaning run."""

    def __init__(self, scenario: VacuumScenario) -> None:
        self.scenario = scenario
        self.reset()

    def reset(self) -> None:
        scenario = self.scenario
        self.layout: GridLayout = scenario.layout
        self.dirt: dict[Position, int] = dict(scenario.dirt_map)
        self.position: Position = scenario.start
        self.step_count = 0
        self.energy_used = 0.0
        self.visited: set[Position] = {scenario.start}
        self.cleaned_rooms: set[Position] = set()
        self._bumped = False
        # A private random stream: dirt re-appears identically for every agent.
        self._spawn_rng = random.Random(f"spawn:{scenario.seed}")

    # -- perception ---------------------------------------------------------------
    def _observe(self, cell: Position, with_exits: bool) -> CellObservation:
        return CellObservation(
            dirt_level=self.dirt.get(cell, 0),
            open_moves=self.layout.open_moves(cell) if with_exits else None,
            floor_cost=self.layout.move_cost(cell),
        )

    def sense(self) -> Percept:
        cells = {self.position: self._observe(self.position, with_exits=True)}
        if self.scenario.sensor == "adjacent":
            for _, neighbor in self.layout.neighbors(self.position):
                cells[neighbor] = self._observe(neighbor, with_exits=False)
        elif self.scenario.sensor == "full":
            for cell in self.layout.free_cells:
                cells[cell] = self._observe(cell, with_exits=True)
        remaining = None
        if self.scenario.battery is not None:
            remaining = max(0.0, self.scenario.battery - self.energy_used)
        return Percept(
            step=self.step_count,
            position=self.position,
            cells=cells,
            bumped=self._bumped,
            energy_used=self.energy_used,
            battery_remaining=remaining,
        )

    # -- action execution -----------------------------------------------------------
    def action_cost(self, action: Action) -> float:
        if action.is_move:
            if self.layout.can_move(self.position, action):
                return self.layout.move_cost(action.apply(self.position))
            return BUMP_ENERGY
        return SUCK_ENERGY if action is Action.SUCK else 0.0

    def can_afford(self, action: Action) -> bool:
        battery = self.scenario.battery
        return battery is None or self.energy_used + self.action_cost(action) <= battery + 1e-9

    def execute(self, action: Action) -> ActionResult:
        before = self.position
        label = self.layout.label
        if action is Action.STOP:
            self._bumped = False
            return ActionResult(action, True, before, before, 0, 0.0, "The agent stopped.")
        if not self.can_afford(action):
            self._bumped = False
            return ActionResult(
                action, False, before, before, 0, 0.0, "Battery too low to perform the action."
            )

        cost = self.action_cost(action)
        removed = 0
        success = True
        bumped = False
        if action.is_move:
            if self.layout.can_move(before, action):
                self.position = action.apply(before)
                self.visited.add(self.position)
                message = f"Moved {action.value} from {label(before)} to {label(self.position)}."
            else:
                success = False
                bumped = True
                message = f"Bumped: moving {action.value} from {label(before)} is blocked."
        else:  # SUCK
            if self.dirt.get(before, 0) > 0:
                removed = 1
                self.dirt[before] -= 1
                if self.dirt[before] == 0:
                    del self.dirt[before]
                    self.cleaned_rooms.add(before)
                    message = f"Room {label(before)} is now clean."
                else:
                    message = f"Removed one dirt unit; {label(before)} is still dirty."
            else:
                message = f"Room {label(before)} was already clean; suction energy was wasted."

        self.energy_used += cost
        self.step_count += 1
        self._bumped = bumped
        spawned = self._spawn_dirt()
        if spawned is not None:
            message += f" New dirt appeared in {label(spawned)}."
        return ActionResult(
            action, success, before, self.position, removed, cost, message, bumped, spawned
        )

    def _spawn_dirt(self) -> Position | None:
        rate = self.scenario.dirt_spawn_rate
        if rate <= 0:
            return None
        # Always draw both numbers so the schedule does not depend on agent behaviour.
        roll = self._spawn_rng.random()
        cell = self._spawn_rng.choice(self.layout.free_cells)
        if roll < rate and self.dirt.get(cell, 0) == 0:
            self.dirt[cell] = 1
            return cell
        return None

    # -- environmental changes ------------------------------------------------------
    def add_dirt(self, cell: Position, level: int = 1) -> None:
        if not self.layout.is_free(cell):
            raise ConfigurationError("dirt can only be added to a free room")
        self.dirt[cell] = max(1, min(MAX_DIRT_LEVEL, self.dirt.get(cell, 0) + level))

    def add_obstacle(self, cell: Position) -> None:
        if cell == self.position:
            raise ConfigurationError("cannot place an obstacle on the agent")
        self.layout = self.layout.with_obstacle(cell, True)
        self.dirt.pop(cell, None)

    def remove_obstacle(self, cell: Position) -> None:
        self.layout = self.layout.with_obstacle(cell, False)

    # -- ground-truth queries (used by the performance measure, never by agents) -----
    def accessible(self) -> frozenset[Position]:
        return self.layout.reachable_from(self.position)

    def dirty_accessible(self) -> list[Position]:
        reachable = self.accessible()
        return sorted(cell for cell, level in self.dirt.items() if level > 0 and cell in reachable)

    def is_clean(self) -> bool:
        """True when no accessible room contains dirt."""
        return not self.dirty_accessible()
