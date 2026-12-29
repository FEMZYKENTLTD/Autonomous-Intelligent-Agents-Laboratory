// Destination search for Practical Exercise 2: weighted location graphs, the
// four search algorithms, heuristics and the navigating agent. Faithful ports
// of src/aial/environments/graph.py, environments/maps.py, algorithms/search.py,
// algorithms/heuristics.py and navigation/navigator.py.

// ---------------------------------------------------------------------------
// Location graph (environments/graph.py)
// ---------------------------------------------------------------------------

/** Sort "A2" before "A10" and letters alphabetically (case-insensitive). */
export function naturalKey(name) {
  const parts = String(name).split(/(\d+)/).filter((p) => p !== "");
  return parts.map((part) => (/^\d+$/.test(part) ? Number(part) : part.toLowerCase()));
}

function compareNatural(a, b) {
  const ka = naturalKey(a);
  const kb = naturalKey(b);
  for (let i = 0; i < Math.min(ka.length, kb.length); i++) {
    if (ka[i] < kb[i]) return -1;
    if (ka[i] > kb[i]) return 1;
  }
  return ka.length - kb.length;
}

function edgeKey(u, v, directed) {
  if (directed) return `${u}|${v}`;
  return compareNatural(u, v) <= 0 ? `${u}|${v}` : `${v}|${u}`;
}

/** Named locations with coordinates and non-negative connection costs. */
export class LocationGraph {
  constructor(name = "map", directed = false, units = "units") {
    this.name = name;
    this.directed = directed;
    this.units = units;
    this._positions = new Map();
    this._adjacency = new Map();
    this.blockedNodes = new Set();
    this.blockedEdges = new Set();
  }

  addNode(name, x = 0.0, y = 0.0) {
    if (!name || !String(name).trim()) throw new Error("location names must be non-empty");
    if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error("coordinates must be finite numbers");
    this._positions.set(name, [x, y]);
    if (!this._adjacency.has(name)) this._adjacency.set(name, new Map());
  }

  addEdge(u, v, cost = null) {
    this._require(u);
    this._require(v);
    if (u === v) throw new Error("a location cannot be connected to itself");
    if (cost === null) {
      const [x1, y1] = this._positions.get(u);
      const [x2, y2] = this._positions.get(v);
      cost = Math.hypot(x2 - x1, y2 - y1);
    }
    if (!Number.isFinite(cost) || cost < 0) throw new Error(`edge cost must be a finite non-negative number, got ${cost}`);
    this._adjacency.get(u).set(v, cost);
    if (!this.directed) this._adjacency.get(v).set(u, cost);
  }

  _require(name) {
    if (!this._positions.has(name)) throw new Error(`unknown location: ${name}`);
  }

  get nodes() {
    return [...this._positions.keys()].sort(compareNatural);
  }

  has(name) {
    return this._positions.has(name);
  }

  get size() {
    return this._positions.size;
  }

  position(name) {
    this._require(name);
    return this._positions.get(name);
  }

  edges() {
    const seen = new Set();
    const result = [];
    for (const u of this.nodes) {
      for (const v of [...this._adjacency.get(u).keys()].sort(compareNatural)) {
        const key = edgeKey(u, v, this.directed);
        if (!seen.has(key)) {
          seen.add(key);
          result.push([key.split("|")[0], key.split("|")[1], this._adjacency.get(u).get(v)]);
        }
      }
    }
    return result;
  }

  isBlocked(u, v) {
    return this.blockedNodes.has(u) || this.blockedNodes.has(v) || this.blockedEdges.has(edgeKey(u, v, this.directed));
  }

  /** Usable (unblocked) connections out of `name` in natural order. */
  neighbors(name) {
    this._require(name);
    if (this.blockedNodes.has(name)) return [];
    return [...this._adjacency.get(name).entries()]
      .filter(([v]) => !this.isBlocked(name, v))
      .sort((a, b) => compareNatural(a[0], b[0]))
      .map(([v, cost]) => [v, cost]);
  }

  hasEdge(u, v) {
    return this._adjacency.get(u)?.has(v) ?? false;
  }

  edgeCost(u, v) {
    if (!this.hasEdge(u, v)) throw new Error(`there is no connection from ${u} to ${v}`);
    return this._adjacency.get(u).get(v);
  }

  pathCost(path) {
    let total = 0.0;
    for (let i = 0; i + 1 < path.length; i++) {
      const u = path[i];
      const v = path[i + 1];
      if (this.isBlocked(u, v)) throw new Error(`route uses a blocked connection ${u} - ${v}`);
      total += this.edgeCost(u, v);
    }
    return total;
  }

  blockEdge(u, v) {
    if (!this.hasEdge(u, v)) throw new Error(`there is no connection from ${u} to ${v}`);
    this.blockedEdges.add(edgeKey(u, v, this.directed));
  }

  unblockEdge(u, v) {
    this.blockedEdges.delete(edgeKey(u, v, this.directed));
  }

  blockNode(name) {
    this._require(name);
    this.blockedNodes.add(name);
  }

  unblockNode(name) {
    this.blockedNodes.delete(name);
  }

  clearBlocks() {
    this.blockedNodes.clear();
    this.blockedEdges.clear();
  }

  copy() {
    const clone = new LocationGraph(this.name, this.directed, this.units);
    clone._positions = new Map(this._positions);
    clone._adjacency = new Map([...this._adjacency.entries()].map(([u, vs]) => [u, new Map(vs)]));
    clone.blockedNodes = new Set(this.blockedNodes);
    clone.blockedEdges = new Set(this.blockedEdges);
    return clone;
  }

  /** The same connections with every cost set to 1 (an unweighted graph). */
  withUnitCosts() {
    const clone = this.copy();
    clone.name = `${this.name} (unit costs)`;
    clone.units = "steps";
    for (const vs of clone._adjacency.values()) for (const v of vs.keys()) vs.set(v, 1.0);
    return clone;
  }
}

// ---------------------------------------------------------------------------
// Maps (environments/maps.py)
// ---------------------------------------------------------------------------

const ROMANIA_LOCATIONS = {
  Arad: [91, 492], Bucharest: [400, 327], Craiova: [253, 288], Drobeta: [165, 299],
  Eforie: [562, 293], Fagaras: [305, 449], Giurgiu: [375, 270], Hirsova: [534, 350],
  Iasi: [473, 506], Lugoj: [165, 379], Mehadia: [168, 339], Neamt: [406, 537],
  Oradea: [131, 571], Pitesti: [320, 368], "Rimnicu Vilcea": [233, 410],
  Sibiu: [207, 457], Timisoara: [94, 410], Urziceni: [456, 350], Vaslui: [509, 444],
  Zerind: [108, 531],
};

const ROMANIA_ROADS = [
  ["Arad", "Zerind", 75], ["Arad", "Sibiu", 140], ["Arad", "Timisoara", 118],
  ["Bucharest", "Urziceni", 85], ["Bucharest", "Pitesti", 101], ["Bucharest", "Giurgiu", 90],
  ["Bucharest", "Fagaras", 211], ["Craiova", "Drobeta", 120],
  ["Craiova", "Rimnicu Vilcea", 146], ["Craiova", "Pitesti", 138], ["Drobeta", "Mehadia", 75],
  ["Eforie", "Hirsova", 86], ["Fagaras", "Sibiu", 99], ["Hirsova", "Urziceni", 98],
  ["Iasi", "Vaslui", 92], ["Iasi", "Neamt", 87], ["Lugoj", "Timisoara", 111],
  ["Lugoj", "Mehadia", 70], ["Oradea", "Zerind", 71], ["Oradea", "Sibiu", 151],
  ["Pitesti", "Rimnicu Vilcea", 97], ["Rimnicu Vilcea", "Sibiu", 80],
  ["Urziceni", "Vaslui", 142],
];

export const ROMANIA_SLD_TO_BUCHAREST = {
  Arad: 366, Bucharest: 0, Craiova: 160, Drobeta: 242, Eforie: 161, Fagaras: 176,
  Giurgiu: 77, Hirsova: 151, Iasi: 226, Lugoj: 244, Mehadia: 241, Neamt: 234,
  Oradea: 380, Pitesti: 100, "Rimnicu Vilcea": 193, Sibiu: 253, Timisoara: 329,
  Urziceni: 80, Vaslui: 199, Zerind: 374,
};

export function romaniaMap() {
  const graph = new LocationGraph("Romania road map", false, "miles");
  for (const [name, [x, y]] of Object.entries(ROMANIA_LOCATIONS)) graph.addNode(name, x, y);
  for (const [u, v, cost] of ROMANIA_ROADS) graph.addEdge(u, v, cost);
  return graph;
}

export function campusMap() {
  const graph = new LocationGraph("University campus", false, "metres");
  for (const [name, x, y] of [
    ["Main Gate", 0, 0], ["Admin Block", 120, 40], ["Library", 250, 20],
    ["Lecture Theatre", 230, 140], ["Computer Lab", 360, 110], ["Engineering", 470, 60],
    ["Innovation Hub", 620, 130], ["Science Block", 485, 180], ["Health Centre", 390, 250],
    ["Sports Complex", 300, 330], ["Hostel", 170, 330], ["Student Union", 60, 270],
    ["Chapel", 10, 140], ["Cafeteria", 120, 180],
  ]) graph.addNode(name, x, y);
  for (const [u, v, cost] of [
    ["Main Gate", "Admin Block", 130], ["Main Gate", "Chapel", 150],
    ["Main Gate", "Sports Complex", 520], ["Admin Block", "Library", 135],
    ["Admin Block", "Cafeteria", 150], ["Library", "Computer Lab", 145],
    ["Library", "Lecture Theatre", 125], ["Lecture Theatre", "Computer Lab", 135],
    ["Lecture Theatre", "Cafeteria", 120], ["Computer Lab", "Engineering", 125],
    ["Engineering", "Innovation Hub", 170], ["Engineering", "Science Block", 160],
    ["Science Block", "Innovation Hub", 150], ["Science Block", "Health Centre", 120],
    ["Health Centre", "Sports Complex", 125], ["Health Centre", "Computer Lab", 150],
    ["Sports Complex", "Hostel", 135], ["Sports Complex", "Innovation Hub", 400],
    ["Hostel", "Student Union", 130], ["Student Union", "Chapel", 145],
    ["Student Union", "Cafeteria", 115], ["Chapel", "Cafeteria", 120],
  ]) graph.addEdge(u, v, cost);
  return graph;
}

export function teachingGraph() {
  const graph = new LocationGraph("Teaching graph", false, "cost units");
  for (const [name, x, y] of [
    ["S", 0.0, 0.0], ["A", 0.5, 2.5], ["B", 3.0, -2.5], ["C", 1.5, 0.0], ["D", 3.0, 0.0],
    ["E", 2.5, 3.0], ["F", 4.5, 2.5], ["H", 4.5, 0.0], ["G", 6.0, 0.0],
  ]) graph.addNode(name, x, y);
  for (const [u, v, cost] of [
    ["S", "A", 3], ["A", "E", 3], ["E", "F", 3], ["F", "G", 4],
    ["S", "B", 5], ["B", "G", 6],
    ["S", "C", 2], ["C", "D", 2], ["D", "H", 2], ["H", "G", 2],
  ]) graph.addEdge(u, v, cost);
  return graph;
}

export const MAPS = {
  romania: romaniaMap,
  campus: campusMap,
  teaching: teachingGraph,
};

export const DEFAULT_ENDPOINTS = {
  romania: ["Arad", "Bucharest"],
  campus: ["Main Gate", "Innovation Hub"],
  teaching: ["S", "G"],
};

// ---------------------------------------------------------------------------
// Search results and traces (algorithms/result.py)
// ---------------------------------------------------------------------------

export const TRACE_FRONTIER_LIMIT = 40;

export const ALGORITHM_TITLES = {
  bfs: "Breadth-First Search",
  dfs: "Depth-First Search",
  ucs: "Uniform-Cost Search",
  astar: "A* Search",
};

export const ALGORITHMS = ["bfs", "dfs", "ucs", "astar"];

// ---------------------------------------------------------------------------
// The four algorithms (algorithms/search.py)
// ---------------------------------------------------------------------------

function prepare(graph, start, goal, algorithm) {
  if (graph.size === 0) throw new Error("the map has no locations");
  for (const [name, role] of [[start, "start"], [goal, "destination"]]) {
    if (!graph.has(name)) throw new Error(`unknown ${role} location: ${name}`);
  }
  const result = { algorithm, start, goal, found: false, path: [], cost: 0.0, expanded: [], generated: 0, iterations: 0, maxFrontier: 0, trace: [], message: "" };
  for (const [name, role] of [[start, "start"], [goal, "destination"]]) {
    if (graph.blockedNodes.has(name)) {
      result.message = `The ${role} ${name} is blocked, so it cannot be used.`;
      return result;
    }
  }
  if (start === goal) {
    result.found = true;
    result.path = [start];
    result.generated = 1;
    result.message = "The start is already the destination.";
    return result;
  }
  return null;
}

function rebuild(parents, node) {
  const path = [node];
  while (parents.get(path[path.length - 1]) !== null && parents.get(path[path.length - 1]) !== undefined) {
    path.push(parents.get(path[path.length - 1]));
  }
  return path.reverse();
}

function finish(result, graph, path) {
  if (path === null) {
    result.message = `No route: ${result.goal} cannot be reached from ${result.start} through open connections.`;
    return result;
  }
  result.found = true;
  result.path = path;
  result.cost = graph.pathCost(path);
  result.message = `Route found with ${path.length - 1} moves and cost ${result.cost}.`;
  return result;
}

export function bfs(graph, start, goal, recordTrace = true) {
  const done = prepare(graph, start, goal, "bfs");
  if (done) return done;
  const result = { algorithm: "bfs", start, goal, found: false, path: [], cost: 0.0, expanded: [], generated: 1, iterations: 0, maxFrontier: 1, trace: [], message: "" };
  const parents = new Map([[start, null]]);
  const depth = new Map([[start, 0]]);
  const frontier = [start];
  while (frontier.length) {
    const node = frontier.shift();
    result.iterations += 1;
    result.expanded.push(node);
    const added = [];
    let reachedGoal = false;
    for (const [neighbor] of graph.neighbors(node)) {
      if (parents.has(neighbor)) continue;
      parents.set(neighbor, node);
      depth.set(neighbor, depth.get(node) + 1);
      added.push(neighbor);
      result.generated += 1;
      if (neighbor === goal) {
        reachedGoal = true;
        break;
      }
      frontier.push(neighbor);
    }
    result.maxFrontier = Math.max(result.maxFrontier, frontier.length);
    if (recordTrace) {
      result.trace.push({
        number: result.iterations,
        node,
        g: depth.get(node),
        h: 0.0,
        added,
        frontier: frontier.slice(0, TRACE_FRONTIER_LIMIT).map((n) => [n, depth.get(n)]),
        explored: [...result.expanded],
        note: reachedGoal ? "goal generated" : "",
      });
    }
    if (reachedGoal) return finish(result, graph, rebuild(parents, goal));
  }
  return finish(result, graph, null);
}

export function dfs(graph, start, goal, recordTrace = true) {
  const done = prepare(graph, start, goal, "dfs");
  if (done) return done;
  const result = { algorithm: "dfs", start, goal, found: false, path: [], cost: 0.0, expanded: [], generated: 1, iterations: 0, maxFrontier: 1, trace: [], message: "" };
  const parents = new Map();
  const depth = new Map();
  const stack = [[start, null]];
  const visited = new Set();
  while (stack.length) {
    const [node, parent] = stack.pop();
    if (visited.has(node)) continue; // an older, shallower stack entry
    visited.add(node);
    parents.set(node, parent);
    depth.set(node, parent === null ? 0 : depth.get(parent) + 1);
    result.iterations += 1;
    const isGoal = node === goal;
    const added = [];
    if (!isGoal) {
      result.expanded.push(node);
      for (const [neighbor] of [...graph.neighbors(node)].reverse()) {
        if (!visited.has(neighbor)) {
          stack.push([neighbor, node]);
          added.push(neighbor);
          result.generated += 1;
        }
      }
    }
    result.maxFrontier = Math.max(result.maxFrontier, stack.length);
    if (recordTrace) {
      const topFirst = [];
      for (let i = stack.length - 1; i >= 0; i--) {
        const [name, via] = stack[i];
        if (!visited.has(name) && !topFirst.some(([n]) => n === name)) {
          topFirst.push([name, depth.get(via) + 1]);
        }
      }
      result.trace.push({
        number: result.iterations,
        node,
        g: depth.get(node),
        h: 0.0,
        added: [...added].reverse(),
        frontier: topFirst.slice(0, TRACE_FRONTIER_LIMIT),
        explored: [...result.expanded],
        note: isGoal ? "goal selected" : "",
      });
    }
    if (isGoal) return finish(result, graph, rebuild(parents, goal));
  }
  return finish(result, graph, null);
}

function bestFirst(graph, start, goal, heuristic, algorithm, recordTrace) {
  const done = prepare(graph, start, goal, algorithm);
  if (done) return done;
  const result = { algorithm, start, goal, found: false, path: [], cost: 0.0, expanded: [], generated: 1, iterations: 0, maxFrontier: 1, trace: [], message: "" };
  const bestG = new Map([[start, 0.0]]);
  const parents = new Map([[start, null]]);
  let counter = 0;
  const hStart = heuristic(start);
  // Entries are [f, h, order, node, g]; ties prefer lower h, then FIFO.
  const frontier = [[hStart, hStart, counter++, start, 0.0]];
  while (frontier.length) {
    frontier.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]) || (a[2] - b[2]));
    const [, hNode, , node, gNode] = frontier.shift();
    if (gNode > bestG.get(node)) continue; // stale entry
    result.iterations += 1;
    const isGoal = node === goal;
    const added = [];
    if (!isGoal) {
      result.expanded.push(node);
      for (const [neighbor, cost] of graph.neighbors(node)) {
        const newG = gNode + cost;
        if (!bestG.has(neighbor) || newG < bestG.get(neighbor)) {
          bestG.set(neighbor, newG);
          parents.set(neighbor, node);
          const h = heuristic(neighbor);
          frontier.push([newG + h, h, counter++, neighbor, newG]);
          added.push(neighbor);
          result.generated += 1;
        }
      }
    }
    result.maxFrontier = Math.max(result.maxFrontier, frontier.length);
    if (recordTrace) {
      const live = frontier.filter((e) => e[4] <= bestG.get(e[3]));
      live.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]) || (a[2] - b[2]));
      result.trace.push({
        number: result.iterations,
        node,
        g: gNode,
        h: hNode,
        added,
        frontier: live.slice(0, TRACE_FRONTIER_LIMIT).map((e) => [e[3], e[0]]),
        explored: [...result.expanded],
        note: isGoal ? "goal selected" : "",
      });
    }
    if (isGoal) return finish(result, graph, rebuild(parents, goal));
  }
  return finish(result, graph, null);
}

export function ucs(graph, start, goal, recordTrace = true) {
  return bestFirst(graph, start, goal, () => 0.0, "ucs", recordTrace);
}

export function astar(graph, start, goal, heuristic, recordTrace = true) {
  return bestFirst(graph, start, goal, heuristic, "astar", recordTrace);
}

export function runSearch(algorithm, graph, start, goal, heuristic = null, recordTrace = true) {
  if (algorithm === "bfs") return bfs(graph, start, goal, recordTrace);
  if (algorithm === "dfs") return dfs(graph, start, goal, recordTrace);
  if (algorithm === "ucs") return ucs(graph, start, goal, recordTrace);
  if (algorithm === "astar") {
    if (heuristic === null) throw new Error("A* needs a heuristic function");
    return astar(graph, start, goal, heuristic, recordTrace);
  }
  throw new Error(`unknown algorithm ${algorithm}; choose from ${ALGORITHMS}`);
}

// ---------------------------------------------------------------------------
// Heuristics (algorithms/heuristics.py)
// ---------------------------------------------------------------------------

export const HEURISTIC_TITLES = {
  euclidean: "Scaled straight-line distance (admissible)",
  manhattan: "Scaled Manhattan distance (admissible)",
  textbook: "Textbook straight-line table to Bucharest (admissible)",
  zero: "h = 0 (A* behaves like UCS)",
  overestimate: "3x straight-line (inadmissible, for demonstration)",
};

function manhattan(a, b) {
  return Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
}

function scale(graph, distance) {
  const ratios = [];
  for (const [u, v, cost] of graph.edges()) {
    const length = distance(graph.position(u), graph.position(v));
    if (length > 0) ratios.push(cost / length);
  }
  return ratios.length ? Math.min(...ratios) : 0.0;
}

function geometric(graph, goal, distance, factor) {
  const scale_ = scale(graph, distance) * factor;
  const target = graph.position(goal);
  return (node) => scale_ * distance(graph.position(node), target);
}

export function makeHeuristic(name, graph, goal) {
  graph.position(goal); // validates the destination
  if (name === "zero") return () => 0.0;
  if (name === "euclidean") return geometric(graph, goal, (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), 1.0);
  if (name === "manhattan") return geometric(graph, goal, manhattan, 1.0);
  if (name === "overestimate") return geometric(graph, goal, (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), 3.0);
  if (name === "textbook") {
    if (goal !== "Bucharest" || ![...graph.nodes].every((n) => ROMANIA_SLD_TO_BUCHAREST[n] !== undefined)) {
      throw new Error("the textbook table only gives distances to Bucharest on the Romania map");
    }
    return (node) => ROMANIA_SLD_TO_BUCHAREST[node];
  }
  throw new Error(`unknown heuristic ${name}; choose from ${Object.keys(HEURISTIC_TITLES)}`);
}

export function defaultHeuristic(graph, goal) {
  if (graph.name === "Romania road map" && goal === "Bucharest") return "textbook";
  if (graph.name.startsWith("Grid")) return "manhattan";
  return "euclidean";
}

// ---------------------------------------------------------------------------
// The navigating agent (navigation/navigator.py)
// ---------------------------------------------------------------------------

export class DestinationSearchAgent {
  constructor(graph, start, goal, algorithm = "astar", heuristic = null, hiddenBlocks = []) {
    this.map = graph.copy();
    this.truth = graph.copy();
    for (const [u, v] of hiddenBlocks) this.truth.blockEdge(u, v);
    this.start = start;
    this.goal = goal;
    this.algorithm = algorithm;
    this.heuristicName = heuristic ?? defaultHeuristic(graph, goal);
    makeHeuristic(this.heuristicName, graph, goal); // validates names early
    runSearch("ucs", graph, start, goal, null, false); // validates locations
    this.reset();
  }

  reset() {
    this.belief = this.map.copy();
    this.location = this.start;
    this.route = [this.start];
    this.cost = 0.0;
    this.plan = [];
    this.steps = [];
    this.searches = [];
    this.status = null; // "arrived", "unreachable" or null while running
  }

  get finished() {
    return this.status !== null;
  }

  _sense() {
    const here = this.location;
    const newlyBlocked = [];
    for (const [neighbor] of this.belief.neighbors(here)) {
      if (this.truth.isBlocked(here, neighbor)) {
        this.belief.blockEdge(here, neighbor);
        newlyBlocked.push(neighbor);
      }
    }
    return [this.belief.neighbors(here).map(([n]) => n), newlyBlocked];
  }

  _search() {
    const heuristic = makeHeuristic(this.heuristicName, this.belief, this.goal);
    const result = runSearch(this.algorithm, this.belief, this.location, this.goal, heuristic, true);
    this.searches.push(result);
    return result;
  }

  step() {
    if (this.finished) return null;
    const here = this.location;
    const [openNeighbors, newlyBlocked] = this._sense();
    const routeSoFar = this.route.join(" -> ");
    const knownBlocks = this.belief.blockedEdges.size;

    let observation = `At ${here}. Open connections lead to: ${openNeighbors.join(", ") || "none"}.`;
    if (newlyBlocked.length) observation += ` Found the way to ${newlyBlocked.join(", ")} blocked.`;

    let replanned = false;
    const planBroken = this.plan.length > 0 && (
      this.plan[0] !== here || (this.plan.length > 1 && !openNeighbors.includes(this.plan[1]))
    );
    let selected;
    let plan = [];
    let reason;
    let outcome;
    let following;
    if (here === this.goal) {
      this.status = "arrived";
      selected = "STOP";
      plan = [];
      reason = "Goal test: the current location is the destination.";
      outcome = `Arrived after ${this.route.length - 1} moves with total cost ${this.cost} ${this.belief.units}.`;
      following = "Nothing: the destination has been reached.";
    } else {
      if (!this.plan.length || planBroken) {
        replanned = this.searches.length > 0;
        const result = this._search();
        this.plan = result.path;
      }
      if (!this.plan.length || this.plan.length < 2) {
        this.status = "unreachable";
        selected = "STOP";
        plan = [];
        reason = `${ALGORITHM_TITLES[this.algorithm]} on the current map finds no route to ${this.goal}.`;
        outcome = `The destination is unreachable from ${here}.`;
        following = "Nothing unless a connection re-opens.";
      } else {
        const nxt = this.plan[1];
        selected = `Move to ${nxt}`;
        plan = [...this.plan];
        const latest = this.searches[this.searches.length - 1];
        const verb = replanned ? "Replanned with" : "Planned with";
        if (planBroken || replanned || this.route.length === 1) {
          reason = `${verb} ${ALGORITHM_TITLES[this.algorithm]} (${latest.expanded.length} nodes expanded): ${this.plan.join(" -> ")}.`;
        } else {
          reason = `Following the current plan: ${this.plan.join(" -> ")}.`;
        }
        const stepCost = this.belief.edgeCost(here, nxt);
        this.cost += stepCost;
        this.location = nxt;
        this.route.push(nxt);
        this.plan = this.plan.slice(1);
        outcome = `Moved to ${nxt} (+${stepCost}, total ${this.cost}).`;
        following = `Sense the connections at ${nxt}; continue the plan or replan if it is broken.`;
      }
    }
    const record = {
      index: this.steps.length + 1,
      location: here,
      observation,
      knowledge: `Map of ${this.belief.size} locations; ${knownBlocks} blocked connection(s) known. Route so far: ${routeSoFar}.`,
      objective: `Reach ${this.goal} from ${this.start}.`,
      available: openNeighbors.map((n) => `Move to ${n}`).concat(["STOP"]),
      selected,
      reason,
      outcome,
      next_consideration: following,
      plan,
      replanned,
      cost_so_far: this.cost,
    };
    this.steps.push(record);
    return record;
  }

  run(maxSteps = 1000) {
    while (!this.finished && this.steps.length < maxSteps) this.step();
    return this;
  }
}
