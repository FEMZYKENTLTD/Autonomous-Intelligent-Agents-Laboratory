// Core geometry, environment and world model - faithful ports of the Python
// reference implementation (src/aial/core/actions.py, environments/grid.py,
// environments/vacuum_world.py, environments/scenarios.py, agents/model.py).
//
// Positions are [row, col] pairs, zero-based, exactly as in Python.

import { rng } from "./rng.js";

// ---------------------------------------------------------------------------
// Actions and grid geometry (core/actions.py)
// ---------------------------------------------------------------------------

export const Action = {
  UP: "UP",
  RIGHT: "RIGHT",
  DOWN: "DOWN",
  LEFT: "LEFT",
  SUCK: "SUCK",
  STOP: "STOP",
};

const DELTAS = {
  UP: [-1, 0],
  RIGHT: [0, 1],
  DOWN: [1, 0],
  LEFT: [0, -1],
};

const OPPOSITE = { UP: "DOWN", DOWN: "UP", LEFT: "RIGHT", RIGHT: "LEFT" };

/** Movement actions in the fixed clockwise order used for tie-breaking. */
export const MOVES = ["UP", "RIGHT", "DOWN", "LEFT"];

export function isMove(action) {
  return Object.prototype.hasOwnProperty.call(DELTAS, action);
}

export function applyAction(action, position) {
  const [dr, dc] = DELTAS[action];
  return [position[0] + dr, position[1] + dc];
}

export function opposite(action) {
  return OPPOSITE[action];
}

/** The move that takes an agent from `source` to adjacent `target`. */
export function directionBetween(source, target) {
  for (const action of MOVES) {
    if (applyAction(action, source)[0] === target[0] && applyAction(action, source)[1] === target[1]) {
      return action;
    }
  }
  throw new Error(`cells ${source} and ${target} are not adjacent`);
}

/** Spreadsheet-style room name: column letter followed by row number (A1, B1, ...). */
export function defaultLabel(position) {
  const [row, col] = position;
  let n = col + 1;
  let letters = "";
  while (n > 0) {
    const remainder = (n - 1) % 26;
    letters = String.fromCharCode(65 + remainder) + letters;
    n = Math.floor((n - 1) / 26);
  }
  return `${letters}${row + 1}`;
}

/** Convert a grid reference such as "B3" into [row, column]. */
export function parseReference(reference) {
  const match = /^([A-Z]+)([1-9][0-9]*)$/.exec(String(reference).trim().toUpperCase());
  if (!match) throw new Error(`invalid grid reference: ${reference}`);
  const [, letters, number] = match;
  let col = 0;
  for (const letter of letters) col = col * 26 + (letter.charCodeAt(0) - 64);
  return [Number(number) - 1, col - 1];
}

export const MAX_SIDE = 30;
export const HARD_FLOOR_COST = 1.0;
export const CARPET_COST = 2.0;

function key2(a, b) {
  return a[0] < b[0] || (a[0] === b[0] && a[1] < b[1]) ? [a, b] : [b, a];
}

/** A building floor plan: every non-obstacle cell is one room. */
export class GridLayout {
  constructor(rows, cols, { obstacles = [], walls = [], carpets = [], names = [] } = {}) {
    this.rows = rows;
    this.cols = cols;
    this.obstacles = new Set(obstacles.map((c) => `${c[0]},${c[1]}`));
    this.carpets = new Set(carpets.map((c) => `${c[0]},${c[1]}`));
    this.walls = new Set(walls.map((w) => key2(w[0], w[1]).map((c) => `${c[0]},${c[1]}`).join("|")));
    this._names = new Map(names.map((n) => [`${n[0][0]},${n[0][1]}`, n[1]]));
    if (!(rows >= 1 && rows <= MAX_SIDE && cols >= 1 && cols <= MAX_SIDE)) {
      throw new Error(`grid must be between 1x1 and ${MAX_SIDE}x${MAX_SIDE}`);
    }
  }

  inBounds(cell) {
    return cell[0] >= 0 && cell[0] < this.rows && cell[1] >= 0 && cell[1] < this.cols;
  }

  isFree(cell) {
    return this.inBounds(cell) && !this.obstacles.has(`${cell[0]},${cell[1]}`);
  }

  get freeCells() {
    const out = [];
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        if (!this.obstacles.has(`${r},${c}`)) out.push([r, c]);
      }
    }
    return out;
  }

  label(cell) {
    return this._names.get(`${cell[0]},${cell[1]}`) ?? defaultLabel(cell);
  }

  moveCost(cell) {
    return this.carpets.has(`${cell[0]},${cell[1]}`) ? CARPET_COST : HARD_FLOOR_COST;
  }

  canMove(cell, action) {
    const target = applyAction(action, cell);
    if (!this.isFree(target)) return false;
    return !this.walls.has(key2(cell, target).map((c) => `${c[0]},${c[1]}`).join("|"));
  }

  openMoves(cell) {
    return MOVES.filter((a) => this.canMove(cell, a));
  }

  neighbors(cell) {
    return this.openMoves(cell).map((a) => [a, applyAction(a, cell)]);
  }

  /** All rooms connected to `start` (breadth-first flood fill). */
  reachableFrom(start) {
    if (!this.isFree(start)) return new Set();
    const seen = new Set([`${start[0]},${start[1]}`]);
    const found = new Set([start]);
    const queue = [start];
    while (queue.length) {
      const cell = queue.shift();
      for (const [, nxt] of this.neighbors(cell)) {
        const key = `${nxt[0]},${nxt[1]}`;
        if (!seen.has(key)) {
          seen.add(key);
          found.add(nxt);
          queue.push(nxt);
        }
      }
    }
    return found;
  }
}

// ---------------------------------------------------------------------------
// Vacuum world (environments/vacuum_world.py)
// ---------------------------------------------------------------------------

export const SENSOR_MODES = ["local", "adjacent", "full"];
export const SUCK_ENERGY = 2.0;
export const BUMP_ENERGY = 1.0;
export const MAX_DIRT_LEVEL = 3;

/** An immutable initial configuration, shared by every agent under comparison. */
export class VacuumScenario {
  constructor({ name, layout, start, dirt = {}, sensor = "local", dirtSpawnRate = 0.0, seed = 0, battery = null, description = "" }) {
    this.name = name;
    this.layout = layout;
    this.start = start;
    this.dirt = new Map(Object.entries(dirt).map(([k, v]) => [k, v]));
    this.sensor = sensor;
    this.dirtSpawnRate = dirtSpawnRate;
    this.seed = seed;
    this.battery = battery;
    this.description = description;
  }

  get dirtMap() {
    return Object.fromEntries(this.dirt);
  }

  withDirt(dirt) {
    const items = Object.entries(dirt)
      .filter(([, level]) => level > 0)
      .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
      .map(([cell, level]) => [cell, level]);
    return new VacuumScenario({ ...this, dirt: Object.fromEntries(items) });
  }
}

/** Mutable, episodic state of one vacuum-cleaning run. */
export class VacuumEnvironment {
  constructor(scenario) {
    this.scenario = scenario;
    this.reset();
  }

  reset() {
    const scenario = this.scenario;
    this.layout = scenario.layout;
    this.dirt = new Map(scenario.dirt);
    this.position = scenario.start;
    this.stepCount = 0;
    this.energyUsed = 0.0;
    this.visited = new Set([`${scenario.start[0]},${scenario.start[1]}`]);
    this.cleanedRooms = new Set();
    this._bumped = false;
    // A private random stream: dirt re-appears identically for every agent.
    this._spawnRng = rng(`spawn:${scenario.seed}`);
  }

  _observe(cell, withExits) {
    const key = `${cell[0]},${cell[1]}`;
    return {
      dirt_level: this.dirt.get(key, 0),
      open_moves: withExits ? this.layout.openMoves(cell) : null,
      floor_cost: this.layout.moveCost(cell),
    };
  }

  sense() {
    const posKey = `${this.position[0]},${this.position[1]}`;
    const cells = { [posKey]: this._observe(this.position, true) };
    if (this.scenario.sensor === "adjacent") {
      for (const [, neighbor] of this.layout.neighbors(this.position)) {
        cells[`${neighbor[0]},${neighbor[1]}`] = this._observe(neighbor, false);
      }
    } else if (this.scenario.sensor === "full") {
      for (const cell of this.layout.freeCells) {
        cells[`${cell[0]},${cell[1]}`] = this._observe(cell, true);
      }
    }
    const remaining =
      this.scenario.battery != null ? Math.max(0.0, this.scenario.battery - this.energyUsed) : null;
    return {
      step: this.stepCount,
      position: this.position,
      cells,
      bumped: this._bumped,
      energy_used: this.energyUsed,
      battery_remaining: remaining,
    };
  }

  actionCost(action) {
    if (isMove(action)) {
      if (this.layout.canMove(this.position, action)) {
        return this.layout.moveCost(applyAction(action, this.position));
      }
      return BUMP_ENERGY;
    }
    return action === Action.SUCK ? SUCK_ENERGY : 0.0;
  }

  canAfford(action) {
    if (this.scenario.battery == null) return true;
    return this.energyUsed + this.actionCost(action) <= this.scenario.battery + 1e-9;
  }

  execute(action) {
    const before = this.position;
    const label = (cell) => this.layout.label(cell);
    if (action === Action.STOP) {
      this._bumped = false;
      return { action, success: true, position_before: before, position_after: before, dirt_removed: 0, energy: 0.0, message: "The agent stopped.", bumped: false, spawned_dirt: null };
    }
    if (!this.canAfford(action)) {
      this._bumped = false;
      return { action, success: false, position_before: before, position_after: before, dirt_removed: 0, energy: 0.0, message: "Battery too low to perform the action.", bumped: false, spawned_dirt: null };
    }

    const cost = this.actionCost(action);
    let removed = 0;
    let success = true;
    let bumped = false;
    let message;
    if (isMove(action)) {
      if (this.layout.canMove(before, action)) {
        this.position = applyAction(action, before);
        this.visited.add(`${this.position[0]},${this.position[1]}`);
        message = `Moved ${action} from ${label(before)} to ${label(this.position)}.`;
      } else {
        success = false;
        bumped = true;
        message = `Bumped: moving ${action} from ${label(before)} is blocked.`;
      }
    } else {
      const key = `${before[0]},${before[1]}`;
      if (this.dirt.get(key, 0) > 0) {
        removed = 1;
        this.dirt.set(key, this.dirt.get(key, 0) - 1);
        if (this.dirt.get(key) === 0) {
          this.dirt.delete(key);
          this.cleanedRooms.add(key);
          message = `Room ${label(before)} is now clean.`;
        } else {
          message = `Removed one dirt unit; ${label(before)} is still dirty.`;
        }
      } else {
        message = `Room ${label(before)} was already clean; suction energy was wasted.`;
      }
    }

    this.energyUsed += cost;
    this.stepCount += 1;
    this._bumped = bumped;
    const spawned = this._spawnDirt();
    if (spawned != null) message += ` New dirt appeared in ${label(spawned)}.`;
    return { action, success, position_before: before, position_after: this.position, dirt_removed: removed, energy: cost, message, bumped, spawned_dirt: spawned };
  }

  _spawnDirt() {
    const rate = this.scenario.dirtSpawnRate;
    if (rate <= 0) return null;
    // Always draw both numbers so the schedule does not depend on agent behaviour.
    const roll = this._spawnRng.random();
    const cell = this._spawnRng.choice(this.layout.freeCells);
    const key = `${cell[0]},${cell[1]}`;
    if (roll < rate && this.dirt.get(key, 0) === 0) {
      this.dirt.set(key, 1);
      return cell;
    }
    return null;
  }

  accessible() {
    return this.layout.reachableFrom(this.position);
  }

  dirtyAccessible() {
    // accessible() returns positions; dirt is keyed by "r,c" strings.
    const reachable = new Set([...this.accessible()].map((cell) => `${cell[0]},${cell[1]}`));
    return [...this.dirt.entries()]
      .filter(([key, level]) => level > 0 && reachable.has(key))
      .map(([key]) => key.split(",").map(Number))
      .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] - b[1]));
  }

  isClean() {
    return this.dirtyAccessible().length === 0;
  }
}

// ---------------------------------------------------------------------------
// Scenario presets and random generation (environments/scenarios.py)
// ---------------------------------------------------------------------------

function cells(...refs) {
  return refs.map(parseReference);
}

function walls(...pairs) {
  return pairs.map(([a, b]) => key2(parseReference(a), parseReference(b)));
}

function dirtFrom(levels) {
  return Object.fromEntries(Object.entries(levels).map(([ref, level]) => [parseReference(ref), level]));
}

export function classicTwoRoom() {
  const layout = new GridLayout(1, 2, { names: [[[0, 0], "A"], [[0, 1], "B"]] });
  const scenario = new VacuumScenario({ name: "Classic two-room world", description: "The textbook vacuum world: two connected rooms A and B, both dirty.", layout, start: [0, 0] });
  return scenario.withDirt({ "0,0": 1, "0,1": 1 });
}

export function studio3x3() {
  const layout = new GridLayout(3, 3, { obstacles: cells("B2"), carpets: cells("C3") });
  const scenario = new VacuumScenario({
    name: "Studio flat (3x3)",
    description: "Eight rooms around a central pillar; small enough for exact Q-learning.",
    layout,
    start: parseReference("A1"),
  });
  return scenario.withDirt(dirtFrom({ C1: 1, A3: 1, C3: 1 }));
}

export function apartment() {
  const layout = new GridLayout(4, 6, {
    obstacles: cells("A1", "D1", "B4", "F4"),
    carpets: cells("E2", "F2", "E3", "F3"),
    walls: walls(["A2", "A3"], ["B2", "B3"], ["B1", "C1"], ["B4", "C4"], ["D1", "E1"], ["D4", "E4"]),
  });
  const scenario = new VacuumScenario({
    name: "Apartment (4x6)",
    description: "Bedroom, kitchen, hallway and a carpeted living room joined by doorways.",
    layout,
    start: parseReference("C1"),
  });
  return scenario.withDirt(dirtFrom({ B1: 1, A2: 1, A4: 1, C3: 1, D4: 1, E1: 1, F2: 2, E3: 1, F1: 1 }));
}

export function officeFloor() {
  const layout = new GridLayout(6, 8, {
    obstacles: cells("B2", "C2", "F1", "G2", "H2", "B5", "C5", "E4", "E5", "G4"),
    carpets: cells("F4", "F5", "G5", "H5", "F6", "G6", "H6", "H4"),
    walls: walls(["D1", "E1"], ["D2", "E2"], ["D4", "E4"], ["D5", "E5"], ["D6", "E6"]),
  });
  const scenario = new VacuumScenario({
    name: "Office floor (6x8)",
    description: "Desks, a meeting room with carpet, and a locked server room (G1, H1) that no agent can reach.",
    layout,
    start: parseReference("A1"),
  });
  return scenario.withDirt(dirtFrom({ D1: 1, A3: 1, C4: 1, A6: 2, D6: 1, E2: 1, H3: 1, G5: 2, F6: 1, H1: 1 }));
}

export function corridorMaze() {
  const layout = new GridLayout(5, 5, { obstacles: cells("D1", "A2", "B2", "D2", "B4", "C4", "D4", "D5") });
  const scenario = new VacuumScenario({
    name: "Corridor maze (5x5)",
    description: "Narrow corridors with dead ends; rewards memory and planning.",
    layout,
    start: parseReference("A1"),
  });
  return scenario.withDirt(dirtFrom({ E1: 1, E5: 1, C5: 1, C1: 1, A4: 1 }));
}

export const PRESETS = {
  classic: classicTwoRoom,
  studio: studio3x3,
  apartment: apartment,
  office: officeFloor,
  maze: corridorMaze,
};

export function preset(key) {
  const make = PRESETS[key];
  if (!make) throw new Error(`unknown preset ${key}`);
  return make();
}

/** Generate a reproducible random building (same algorithm and seed as Python). */
export function randomScenario({
  rows,
  cols,
  obstacleDensity = 0.15,
  dirtDensity = 0.4,
  carpetDensity = 0.0,
  maxDirtLevel = 1,
  seed = 0,
  sensor = "local",
  dirtSpawnRate = 0.0,
  connected = true,
}) {
  const r = rng(`layout:${seed}:${rows}x${cols}`);
  const every = [];
  for (let rr = 0; rr < rows; rr++) for (let cc = 0; cc < cols; cc++) every.push([rr, cc]);
  const start = r.choice(every);
  const others = every.filter((cell) => cell[0] !== start[0] || cell[1] !== start[1]);
  let count = Math.min(others.length, Math.round(obstacleDensity * every.length));

  let layout = null;
  while (layout === null) {
    for (let attempt = 0; attempt < 200; attempt++) {
      const sampled = r.sample(others, count);
      const candidate = new GridLayout(rows, cols, { obstacles: sampled });
      if (!connected || candidate.reachableFrom(start).size === candidate.freeCells.length) {
        layout = candidate;
        break;
      }
    }
    if (layout === null) count -= 1; // too crowded to stay connected
  }

  const free = layout.freeCells;
  const carpets = r.sample(free, Math.round(carpetDensity * free.length));
  // layout.obstacles holds "r,c" keys; the constructor wants [r, c] pairs.
  const obstacles = [...layout.obstacles].map((key) => key.split(",").map(Number));
  layout = new GridLayout(rows, cols, { obstacles, carpets });
  const dirt = {};
  for (const cell of free) {
    if (r.random() < dirtDensity) dirt[`${cell[0]},${cell[1]}`] = r.randint(1, maxDirtLevel);
  }
  if (dirtDensity > 0 && Object.keys(dirt).length === 0) {
    const fallback = r.choice(free);
    dirt[`${fallback[0]},${fallback[1]}`] = 1;
  }
  const scenario = new VacuumScenario({
    name: `Random ${rows}x${cols} (seed ${seed})`,
    description: "Randomly generated building.",
    layout,
    start,
    sensor,
    dirtSpawnRate,
    seed,
  });
  return scenario.withDirt(dirt);
}

// ---------------------------------------------------------------------------
// The internal state of model-based agents (agents/model.py)
// ---------------------------------------------------------------------------

/** Incrementally built map of the building, built only from percepts. */
export class WorldModel {
  constructor(labeler = defaultLabel) {
    this.label = labeler;
    this.cells = new Map(); // key -> { dirt_level, explored, floor_cost, visits, last_seen, exits }
    this.blocked = new Set(); // "cell|move"
    this.position = null;
    this.history = [];
    this.previousPercept = null;
    this.changes = [];
  }

  static key(position) {
    return `${position[0]},${position[1]}`;
  }

  update(percept) {
    const changes = [];
    for (const [key, observation] of Object.entries(percept.cells)) {
      const position = key.split(",").map(Number);
      let known = this.cells.get(key);
      if (known === undefined) {
        known = { dirt_level: null, explored: false, floor_cost: null, visits: 0, last_seen: null, exits: new Set() };
        this.cells.set(key, known);
        changes.push(`discovered room ${this.label(position)}`);
      }
      const level = observation.dirt_level;
      if (known.dirt_level !== level) {
        const status = level ? "dirty" : "clean";
        if (known.dirt_level === null) {
          changes.push(`${this.label(position)} observed ${status}`);
        } else {
          changes.push(`${this.label(position)} changed to ${status} (level ${level})`);
        }
        known.dirt_level = level;
      }
      if (observation.floor_cost != null) known.floor_cost = observation.floor_cost;
      known.last_seen = percept.step;
      if (observation.open_moves != null) {
        known.explored = true;
        this._updateExits(position, observation.open_moves, changes);
      }
    }
    if (this.position === null || percept.position[0] !== this.position[0] || percept.position[1] !== this.position[1]) {
      this.position = percept.position;
      this.history.push(percept.position);
      const here = this.cells.get(WorldModel.key(percept.position));
      if (here) here.visits += 1;
    }
    this.previousPercept = percept;
    this.changes = changes;
    return changes;
  }

  _updateExits(position, openMoves, changes) {
    const here = this.cells.get(WorldModel.key(position));
    for (const move of MOVES) {
      const target = applyAction(move, position);
      const targetKey = WorldModel.key(target);
      if (openMoves.includes(move)) {
        if (!here.exits.has(move)) {
          here.exits.add(move);
          if (!this.cells.has(targetKey)) {
            this.cells.set(targetKey, { dirt_level: null, explored: false, floor_cost: null, visits: 0, last_seen: null, exits: new Set() });
            changes.push(`discovered room ${this.label(target)}`);
          }
          this.cells.get(targetKey).exits.add(opposite(move));
        }
        this.blocked.delete(`${WorldModel.key(position)}|${move}`);
        this.blocked.delete(`${targetKey}|${opposite(move)}`);
      } else if (here.exits.has(move)) {
        here.exits.delete(move);
        if (this.cells.has(targetKey)) this.cells.get(targetKey).exits.delete(opposite(move));
        changes.push(`exit ${move} from ${this.label(position)} is now blocked`);
        this.blocked.add(`${WorldModel.key(position)}|${move}`);
      }
    }
  }

  dirt(position) {
    const cell = this.cells.get(WorldModel.key(position));
    return cell === undefined ? null : cell.dirt_level;
  }

  floorCost(position) {
    const cell = this.cells.get(WorldModel.key(position));
    if (cell === undefined || cell.floor_cost === null) return 1.0;
    return cell.floor_cost;
  }

  visited(position) {
    const cell = this.cells.get(WorldModel.key(position));
    return cell !== undefined && cell.visits > 0;
  }

  explored(position) {
    const cell = this.cells.get(WorldModel.key(position));
    return cell !== undefined && cell.explored;
  }

  needsAttention(position) {
    const level = this.dirt(position);
    return level === null || level > 0 || !this.explored(position);
  }

  confirmedClean(position) {
    return !this.needsAttention(position);
  }

  status(position) {
    const level = this.dirt(position);
    if (level === null) return "unknown";
    return level > 0 ? "dirty" : "clean";
  }

  neighbors(position) {
    const cell = this.cells.get(WorldModel.key(position));
    if (cell === undefined) return [];
    return MOVES.filter((move) => cell.exits.has(move)).map((move) => [move, applyAction(move, position)]);
  }

  knownDirty() {
    return [...this.cells.entries()].filter(([, c]) => c.dirt_level).map(([k]) => k.split(",").map(Number)).sort(comparePositions);
  }

  distances(start) {
    const depth = new Map([[WorldModel.key(start), 0]]);
    const queue = [start];
    while (queue.length) {
      const cell = queue.shift();
      for (const [, nxt] of this.neighbors(cell)) {
        const key = WorldModel.key(nxt);
        if (!depth.has(key)) {
          depth.set(key, depth.get(WorldModel.key(cell)) + 1);
          queue.push(nxt);
        }
      }
    }
    return depth;
  }

  /** Fewest-moves route (BFS over known exits) to the nearest match; excludes `start`. */
  path(start, predicate) {
    if (predicate(start)) return [];
    const parents = new Map();
    const seen = new Set([WorldModel.key(start)]);
    const queue = [start];
    while (queue.length) {
      const cell = queue.shift();
      for (const [, nxt] of this.neighbors(cell)) {
        const key = WorldModel.key(nxt);
        if (seen.has(key)) continue;
        seen.add(key);
        parents.set(key, cell);
        if (predicate(nxt)) {
          const route = [nxt];
          while (parents.get(WorldModel.key(route[route.length - 1])) !== start) {
            route.push(parents.get(WorldModel.key(route[route.length - 1])));
          }
          return route.reverse();
        }
        queue.push(nxt);
      }
    }
    return null;
  }

  /** Dijkstra over known exits using floor costs (energy) as edge weights. */
  cheapestRoutes(start) {
    const cost = new Map([[WorldModel.key(start), 0.0]]);
    const moves = new Map([[WorldModel.key(start), 0]]);
    const parent = new Map();
    const frontier = [[0.0, 0, start]];
    const done = new Set();
    while (frontier.length) {
      frontier.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
      const [g, steps, cell] = frontier.shift();
      const cellKey = WorldModel.key(cell);
      if (done.has(cellKey)) continue;
      done.add(cellKey);
      for (const [, nxt] of this.neighbors(cell)) {
        const nxtKey = WorldModel.key(nxt);
        const candidate = [g + this.floorCost(nxt), steps + 1];
        if (!cost.has(nxtKey) || candidate[0] < cost.get(nxtKey) || (candidate[0] === cost.get(nxtKey) && candidate[1] < moves.get(nxtKey))) {
          cost.set(nxtKey, candidate[0]);
          moves.set(nxtKey, candidate[1]);
          parent.set(nxtKey, cell);
          frontier.push([candidate[0], candidate[1], nxt]);
        }
      }
    }
    return { cost, moves, parent };
  }

  /** Rooms (including the current one) that still need attention and are reachable. */
  reachableAttention() {
    if (this.position === null) return [];
    const seen = new Set([WorldModel.key(this.position)]);
    const queue = [this.position];
    const pending = [];
    while (queue.length) {
      const cell = queue.shift();
      if (this.needsAttention(cell)) pending.push(cell);
      for (const [, nxt] of this.neighbors(cell)) {
        const key = WorldModel.key(nxt);
        if (!seen.has(key)) {
          seen.add(key);
          queue.push(nxt);
        }
      }
    }
    return pending.sort(comparePositions);
  }

  unreachableAttention() {
    const reachable = new Set(this.reachableAttention().map(WorldModel.key));
    return [...this.cells.entries()]
      .filter(([k, cell]) => this.needsAttention(k.split(",").map(Number)) && !reachable.has(k))
      .map(([k]) => k.split(",").map(Number))
      .sort(comparePositions);
  }

  summary() {
    const ordered = [...this.cells.keys()].sort();
    return {
      position: this.position === null ? null : this.label(this.position),
      rooms_discovered: ordered.length,
      rooms_visited: ordered.filter((k) => this.visited(k.split(",").map(Number))).length,
      known_clean: ordered.filter((k) => this.status(k.split(",").map(Number)) === "clean").map((k) => this.label(k.split(",").map(Number))),
      known_dirty: ordered.filter((k) => this.status(k.split(",").map(Number)) === "dirty").map((k) => this.label(k.split(",").map(Number))),
      unchecked: ordered.filter((k) => this.status(k.split(",").map(Number)) === "unknown").map((k) => this.label(k.split(",").map(Number))),
      unexplored: ordered.filter((k) => !this.explored(k.split(",").map(Number))).map((k) => this.label(k.split(",").map(Number))),
      movement_history: this.history.slice(-20).map((p) => this.label(p)),
      last_changes: this.changes,
    };
  }
}

function comparePositions(a, b) {
  return a[0] - b[0] || a[1] - b[1];
}

// ---------------------------------------------------------------------------
// Percept descriptions (agents/describe.py)
// ---------------------------------------------------------------------------

/** Turn a percept into the plain-language observation shown to users. */
export function describePercept(percept, label) {
  let text = `Room ${label(percept.position)} is ${percept.cells[WorldModel.key(percept.position)].dirt_level > 0 ? "Dirty" : "Clean"}`;
  const current = percept.cells[WorldModel.key(percept.position)];
  if (current.dirt_level > 1) text += ` (dirt level ${current.dirt_level})`;
  const exits = current.open_moves ? current.open_moves.join(", ") : "none";
  text += `; open exits: ${exits}`;
  const others = Object.entries(percept.cells).filter(([k]) => k !== WorldModel.key(percept.position));
  if (others.length) {
    const dirty = others.filter(([, o]) => o.dirt_level > 0).map(([k]) => label(k.split(",").map(Number))).sort();
    if (dirty.length > 6) text += `; sensors report ${dirty.length} other dirty rooms`;
    else if (dirty.length) text += `; sensors also report dirt in ${dirty.join(", ")}`;
    else text += "; no dirt in the other sensed rooms";
  }
  if (percept.bumped) text += "; the last move bumped into an obstacle";
  return text + ".";
}
