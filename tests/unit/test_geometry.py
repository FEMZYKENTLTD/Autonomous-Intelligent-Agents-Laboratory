"""Grid references, directions and building layouts."""

import pytest

from aial.core.actions import Action, default_label, direction_between
from aial.core.exceptions import ConfigurationError
from aial.environments.grid import GridLayout, parse_reference


@pytest.mark.parametrize(
    ("cell", "label"), [((0, 0), "A1"), ((2, 1), "B3"), ((0, 25), "Z1"), ((4, 26), "AA5")]
)
def test_labels_and_references_are_inverse(cell, label):
    assert default_label(cell) == label
    assert parse_reference(label) == cell


@pytest.mark.parametrize("bad", ["", "1A", "A0", "A-1", "??"])
def test_invalid_references_are_rejected(bad):
    with pytest.raises(ConfigurationError):
        parse_reference(bad)


def test_direction_between_adjacent_cells():
    assert direction_between((1, 1), (0, 1)) is Action.UP
    assert direction_between((1, 1), (1, 2)) is Action.RIGHT
    assert Action.LEFT.opposite is Action.RIGHT
    with pytest.raises(ValueError, match="not adjacent"):
        direction_between((0, 0), (2, 0))


def test_walls_and_obstacles_block_movement_and_reachability():
    layout = GridLayout(
        rows=1,
        cols=4,
        walls=frozenset({frozenset({(0, 1), (0, 2)})}),
    )
    assert layout.open_moves((0, 1)) == (Action.LEFT,)
    assert layout.reachable_from((0, 0)) == {(0, 0), (0, 1)}
    blocked = GridLayout(rows=1, cols=3).with_obstacle((0, 1))
    assert blocked.reachable_from((0, 0)) == {(0, 0)}
    assert blocked.with_obstacle((0, 1), present=False).reachable_from((0, 0)) == {
        (0, 0),
        (0, 1),
        (0, 2),
    }


def test_layout_round_trips_through_a_dictionary():
    layout = GridLayout(
        rows=3,
        cols=3,
        obstacles=frozenset({(1, 1)}),
        carpets=frozenset({(2, 2)}),
        walls=frozenset({frozenset({(0, 0), (0, 1)})}),
        names=(((0, 0), "Lobby"),),
    )
    assert GridLayout.from_dict(layout.to_dict()) == layout
    assert layout.label((0, 0)) == "Lobby"
    assert layout.position_of("Lobby") == (0, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rows": 0, "cols": 3},
        {"rows": 31, "cols": 3},
        {"rows": 2, "cols": 2, "obstacles": frozenset({(5, 5)})},
        {"rows": 3, "cols": 3, "walls": frozenset({frozenset({(0, 0), (1, 1)})})},
    ],
)
def test_invalid_layouts_are_rejected(kwargs):
    with pytest.raises(ConfigurationError):
        GridLayout(**kwargs)
