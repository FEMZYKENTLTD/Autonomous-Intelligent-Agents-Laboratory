"""Navigation map presets."""

from __future__ import annotations

from collections.abc import Callable

from aial.core.exceptions import ConfigurationError
from aial.environments.graph import LocationGraph
from aial.environments.grid import GridLayout

# Russell & Norvig (4th ed.), Figure 3.1 road distances in miles; drawing
# coordinates and Figure 3.16 straight-line distances to Bucharest as
# transcribed in the aimacode/aima-python repository (MIT licence).
_ROMANIA_LOCATIONS = {
    "Arad": (91, 492), "Bucharest": (400, 327), "Craiova": (253, 288), "Drobeta": (165, 299),
    "Eforie": (562, 293), "Fagaras": (305, 449), "Giurgiu": (375, 270), "Hirsova": (534, 350),
    "Iasi": (473, 506), "Lugoj": (165, 379), "Mehadia": (168, 339), "Neamt": (406, 537),
    "Oradea": (131, 571), "Pitesti": (320, 368), "Rimnicu Vilcea": (233, 410),
    "Sibiu": (207, 457), "Timisoara": (94, 410), "Urziceni": (456, 350), "Vaslui": (509, 444),
    "Zerind": (108, 531),
}  # fmt: skip
_ROMANIA_ROADS = [
    ("Arad", "Zerind", 75), ("Arad", "Sibiu", 140), ("Arad", "Timisoara", 118),
    ("Bucharest", "Urziceni", 85), ("Bucharest", "Pitesti", 101), ("Bucharest", "Giurgiu", 90),
    ("Bucharest", "Fagaras", 211), ("Craiova", "Drobeta", 120),
    ("Craiova", "Rimnicu Vilcea", 146), ("Craiova", "Pitesti", 138), ("Drobeta", "Mehadia", 75),
    ("Eforie", "Hirsova", 86), ("Fagaras", "Sibiu", 99), ("Hirsova", "Urziceni", 98),
    ("Iasi", "Vaslui", 92), ("Iasi", "Neamt", 87), ("Lugoj", "Timisoara", 111),
    ("Lugoj", "Mehadia", 70), ("Oradea", "Zerind", 71), ("Oradea", "Sibiu", 151),
    ("Pitesti", "Rimnicu Vilcea", 97), ("Rimnicu Vilcea", "Sibiu", 80),
    ("Urziceni", "Vaslui", 142),
]  # fmt: skip
ROMANIA_SLD_TO_BUCHAREST = {
    "Arad": 366, "Bucharest": 0, "Craiova": 160, "Drobeta": 242, "Eforie": 161, "Fagaras": 176,
    "Giurgiu": 77, "Hirsova": 151, "Iasi": 226, "Lugoj": 244, "Mehadia": 241, "Neamt": 234,
    "Oradea": 380, "Pitesti": 100, "Rimnicu Vilcea": 193, "Sibiu": 253, "Timisoara": 329,
    "Urziceni": 80, "Vaslui": 199, "Zerind": 374,
}  # fmt: skip


def romania_map() -> LocationGraph:
    graph = LocationGraph("Romania road map", units="miles")
    for name, (x, y) in _ROMANIA_LOCATIONS.items():
        graph.add_node(name, x, y)
    for u, v, cost in _ROMANIA_ROADS:
        graph.add_edge(u, v, cost)
    return graph


def campus_map() -> LocationGraph:
    """A fictional university campus; costs are walking distances in metres."""
    graph = LocationGraph("University campus", units="metres")
    for name, x, y in [
        ("Main Gate", 0, 0), ("Admin Block", 120, 40), ("Library", 250, 20),
        ("Lecture Theatre", 230, 140), ("Computer Lab", 360, 110), ("Engineering", 470, 60),
        ("Innovation Hub", 620, 130), ("Science Block", 485, 180), ("Health Centre", 390, 250),
        ("Sports Complex", 300, 330), ("Hostel", 170, 330), ("Student Union", 60, 270),
        ("Chapel", 10, 140), ("Cafeteria", 120, 180),
    ]:  # fmt: skip
        graph.add_node(name, x, y)
    for u, v, cost in [
        ("Main Gate", "Admin Block", 130), ("Main Gate", "Chapel", 150),
        ("Main Gate", "Sports Complex", 520), ("Admin Block", "Library", 135),
        ("Admin Block", "Cafeteria", 150), ("Library", "Computer Lab", 145),
        ("Library", "Lecture Theatre", 125), ("Lecture Theatre", "Computer Lab", 135),
        ("Lecture Theatre", "Cafeteria", 120), ("Computer Lab", "Engineering", 125),
        ("Engineering", "Innovation Hub", 170), ("Engineering", "Science Block", 160),
        ("Science Block", "Innovation Hub", 150), ("Science Block", "Health Centre", 120),
        ("Health Centre", "Sports Complex", 125), ("Health Centre", "Computer Lab", 150),
        ("Sports Complex", "Hostel", 135), ("Sports Complex", "Innovation Hub", 400),
        ("Hostel", "Student Union", 130), ("Student Union", "Chapel", 145),
        ("Student Union", "Cafeteria", 115), ("Chapel", "Cafeteria", 120),
    ]:  # fmt: skip
        graph.add_edge(u, v, cost)
    return graph


def teaching_graph() -> LocationGraph:
    """A small graph where BFS, DFS, UCS and A* behave visibly differently."""
    graph = LocationGraph("Teaching graph", units="cost units")
    for name, x, y in [
        ("S", 0.0, 0.0), ("A", 0.5, 2.5), ("B", 3.0, -2.5), ("C", 1.5, 0.0), ("D", 3.0, 0.0),
        ("E", 2.5, 3.0), ("F", 4.5, 2.5), ("H", 4.5, 0.0), ("G", 6.0, 0.0),
    ]:  # fmt: skip
        graph.add_node(name, x, y)
    for u, v, cost in [
        ("S", "A", 3), ("A", "E", 3), ("E", "F", 3), ("F", "G", 4),
        ("S", "B", 5), ("B", "G", 6),
        ("S", "C", 2), ("C", "D", 2), ("D", "H", 2), ("H", "G", 2),
    ]:  # fmt: skip
        graph.add_edge(u, v, cost)
    return graph


def grid_graph(layout: GridLayout, name: str = "Grid maze") -> LocationGraph:
    """Turn a grid layout into a 4-connected graph.

    Each step costs the mean of the two rooms' floor costs, so costs stay
    symmetric and never drop below 1 (keeping the Manhattan heuristic admissible).
    """
    graph = LocationGraph(name, units="energy units")
    for cell in layout.free_cells:
        graph.add_node(layout.label(cell), cell[1], layout.rows - 1 - cell[0])
    for cell in layout.free_cells:
        for _, neighbor in layout.neighbors(cell):
            cost = (layout.move_cost(cell) + layout.move_cost(neighbor)) / 2
            graph.add_edge(layout.label(cell), layout.label(neighbor), cost)
    return graph


MAPS: dict[str, Callable[[], LocationGraph]] = {
    "campus": campus_map,
    "romania": romania_map,
    "teaching": teaching_graph,
}

DEFAULT_ENDPOINTS: dict[str, tuple[str, str]] = {
    "campus": ("Main Gate", "Innovation Hub"),
    "romania": ("Arad", "Bucharest"),
    "teaching": ("S", "G"),
}


def map_preset(key: str) -> LocationGraph:
    try:
        return MAPS[key]()
    except KeyError:
        raise ConfigurationError(f"unknown map {key!r}; choose from {sorted(MAPS)}") from None
