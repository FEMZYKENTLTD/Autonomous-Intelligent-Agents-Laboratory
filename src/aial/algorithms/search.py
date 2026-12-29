"""Breadth-first, depth-first, uniform-cost and A* search.

All four operate on a :class:`~aial.environments.graph.LocationGraph`, ignore
blocked connections and consider neighbours in alphabetical order, so results are
deterministic.

* **BFS** expands nodes level by level (FIFO queue) and applies the goal test as
  successors are generated. It returns a path with the fewest connections, which
  is a cheapest path only when all connections cost the same.
* **DFS** follows one branch as deep as possible (LIFO stack) with a visited set.
  It is complete on finite graphs but gives no optimality guarantee.
* **UCS** removes the node with the lowest path cost g(n) (priority queue). With
  non-negative costs it returns a cheapest path.
* **A\\*** removes the node with the lowest f(n) = g(n) + h(n). It returns a
  cheapest path when h is admissible; a node is re-opened if a cheaper route to
  it is found later, so consistency is not required.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from heapq import heappop, heappush, nsmallest
from itertools import count

from aial.algorithms.result import SearchResult, SearchStep
from aial.core.exceptions import InvalidNodeError
from aial.environments.graph import LocationGraph

Heuristic = Callable[[str], float]
TRACE_FRONTIER_LIMIT = 40

ALGORITHM_TITLES = {
    "bfs": "Breadth-First Search",
    "dfs": "Depth-First Search",
    "ucs": "Uniform-Cost Search",
    "astar": "A* Search",
}


def _prepare(graph: LocationGraph, start: str, goal: str, algorithm: str) -> SearchResult | None:
    """Validate the request; return a finished result for trivial cases."""
    if len(graph) == 0:
        raise InvalidNodeError("the map has no locations")
    for name, role in ((start, "start"), (goal, "destination")):
        if name not in graph:
            raise InvalidNodeError(f"unknown {role} location: {name!r}")
    result = SearchResult(algorithm=algorithm, start=start, goal=goal)
    for name, role in ((start, "start"), (goal, "destination")):
        if name in graph.blocked_nodes:
            result.message = f"The {role} {name!r} is blocked, so it cannot be used."
            return result
    if start == goal:
        result.found, result.path, result.generated = True, [start], 1
        result.message = "The start is already the destination."
        return result
    return None


def _rebuild(parents: dict[str, str | None], node: str) -> list[str]:
    path = [node]
    while parents[path[-1]] is not None:
        path.append(parents[path[-1]])
    return path[::-1]


def _finish(result: SearchResult, graph: LocationGraph, path: list[str] | None) -> SearchResult:
    if path is None:
        result.message = (
            f"No route: {result.goal!r} cannot be reached from {result.start!r} through open "
            "connections."
        )
        return result
    result.found = True
    result.path = path
    result.cost = graph.path_cost(path)
    result.message = f"Route found with {result.moves} moves and cost {result.cost:g}."
    return result


def bfs(graph: LocationGraph, start: str, goal: str, record_trace: bool = True) -> SearchResult:
    """Breadth-first search (graph search, early goal test)."""
    done = _prepare(graph, start, goal, "bfs")
    if done:
        return done
    result = SearchResult(algorithm="bfs", start=start, goal=goal, generated=1)
    parents: dict[str, str | None] = {start: None}
    depth = {start: 0}
    frontier: deque[str] = deque([start])
    result.max_frontier = 1
    while frontier:
        node = frontier.popleft()
        result.iterations += 1
        result.expanded.append(node)
        added = []
        reached_goal = False
        for neighbor, _ in graph.neighbors(node):
            if neighbor in parents:
                continue
            parents[neighbor] = node
            depth[neighbor] = depth[node] + 1
            added.append(neighbor)
            result.generated += 1
            if neighbor == goal:
                reached_goal = True
                break
            frontier.append(neighbor)
        result.max_frontier = max(result.max_frontier, len(frontier))
        if record_trace:
            result.trace.append(
                SearchStep(
                    number=result.iterations,
                    node=node,
                    g=depth[node],
                    h=0.0,
                    added=tuple(added),
                    frontier=tuple((n, depth[n]) for n in list(frontier)[:TRACE_FRONTIER_LIMIT]),
                    explored=tuple(result.expanded),
                    note="goal generated" if reached_goal else "",
                )
            )
        if reached_goal:
            return _finish(result, graph, _rebuild(parents, goal))
    return _finish(result, graph, None)


def dfs(graph: LocationGraph, start: str, goal: str, record_trace: bool = True) -> SearchResult:
    """Depth-first search (iterative graph search; goal test on expansion)."""
    done = _prepare(graph, start, goal, "dfs")
    if done:
        return done
    result = SearchResult(algorithm="dfs", start=start, goal=goal, generated=1)
    parents: dict[str, str | None] = {}
    depth: dict[str, int] = {}
    stack: list[tuple[str, str | None]] = [(start, None)]
    visited: set[str] = set()
    result.max_frontier = 1
    while stack:
        node, parent = stack.pop()
        if node in visited:
            continue  # an older, shallower stack entry for an already visited node
        visited.add(node)
        parents[node] = parent
        depth[node] = 0 if parent is None else depth[parent] + 1
        result.iterations += 1
        is_goal = node == goal
        added = []
        if not is_goal:
            result.expanded.append(node)
            for neighbor, _ in reversed(graph.neighbors(node)):
                if neighbor not in visited:
                    stack.append((neighbor, node))
                    added.append(neighbor)
                    result.generated += 1
        result.max_frontier = max(result.max_frontier, len(stack))
        if record_trace:
            top_first = []
            for name, via in reversed(stack):
                if name not in visited and name not in (n for n, _ in top_first):
                    top_first.append((name, float(depth[via] + 1)))
            result.trace.append(
                SearchStep(
                    number=result.iterations,
                    node=node,
                    g=depth[node],
                    h=0.0,
                    added=tuple(reversed(added)),
                    frontier=tuple(top_first[:TRACE_FRONTIER_LIMIT]),
                    explored=tuple(result.expanded),
                    note="goal selected" if is_goal else "",
                )
            )
        if is_goal:
            return _finish(result, graph, _rebuild(parents, goal))
    return _finish(result, graph, None)


def _best_first(
    graph: LocationGraph,
    start: str,
    goal: str,
    heuristic: Heuristic,
    algorithm: str,
    record_trace: bool,
) -> SearchResult:
    done = _prepare(graph, start, goal, algorithm)
    if done:
        return done
    result = SearchResult(algorithm=algorithm, start=start, goal=goal, generated=1)
    best_g = {start: 0.0}
    parents: dict[str, str | None] = {start: None}
    order = count()
    h_start = heuristic(start)
    # Entries are (f, h, insertion order, node, g); ties prefer lower h, then FIFO.
    frontier = [(h_start, h_start, next(order), start, 0.0)]
    result.max_frontier = 1
    while frontier:
        _, h_node, _, node, g_node = heappop(frontier)
        if g_node > best_g[node]:
            continue  # stale entry: a cheaper route was queued later
        result.iterations += 1
        is_goal = node == goal
        added = []
        if not is_goal:
            result.expanded.append(node)
            for neighbor, cost in graph.neighbors(node):
                new_g = g_node + cost
                if neighbor not in best_g or new_g < best_g[neighbor]:
                    best_g[neighbor] = new_g
                    parents[neighbor] = node
                    h = heuristic(neighbor)
                    heappush(frontier, (new_g + h, h, next(order), neighbor, new_g))
                    added.append(neighbor)
                    result.generated += 1
        result.max_frontier = max(result.max_frontier, len(frontier))
        if record_trace:
            live = [e for e in frontier if e[4] <= best_g[e[3]]]
            result.trace.append(
                SearchStep(
                    number=result.iterations,
                    node=node,
                    g=g_node,
                    h=h_node,
                    added=tuple(added),
                    frontier=tuple(
                        (e[3], e[0]) for e in nsmallest(TRACE_FRONTIER_LIMIT, live)
                    ),
                    explored=tuple(result.expanded),
                    note="goal selected" if is_goal else "",
                )
            )
        if is_goal:
            return _finish(result, graph, _rebuild(parents, goal))
    return _finish(result, graph, None)


def ucs(graph: LocationGraph, start: str, goal: str, record_trace: bool = True) -> SearchResult:
    """Uniform-cost search: best-first on g(n)."""
    return _best_first(graph, start, goal, lambda _: 0.0, "ucs", record_trace)


def astar(
    graph: LocationGraph,
    start: str,
    goal: str,
    heuristic: Heuristic,
    record_trace: bool = True,
) -> SearchResult:
    """A* search: best-first on f(n) = g(n) + h(n)."""
    return _best_first(graph, start, goal, heuristic, "astar", record_trace)


ALGORITHMS = ("bfs", "dfs", "ucs", "astar")


def run_search(
    algorithm: str,
    graph: LocationGraph,
    start: str,
    goal: str,
    heuristic: Heuristic | None = None,
    record_trace: bool = True,
) -> SearchResult:
    if algorithm == "bfs":
        return bfs(graph, start, goal, record_trace)
    if algorithm == "dfs":
        return dfs(graph, start, goal, record_trace)
    if algorithm == "ucs":
        return ucs(graph, start, goal, record_trace)
    if algorithm == "astar":
        if heuristic is None:
            raise ValueError("A* needs a heuristic function")
        return astar(graph, start, goal, heuristic, record_trace)
    raise ValueError(f"unknown algorithm {algorithm!r}; choose from {ALGORITHMS}")
