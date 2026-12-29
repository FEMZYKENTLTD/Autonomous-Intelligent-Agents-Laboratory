// Tabular Q-learning, state encoders and training for the vacuum agent.
// Faithful port of src/aial/learning/{q_learning,encoders,vacuum_training}.py.
//
// The reward model, epsilon schedule, state representations and update rule are
// reproduced exactly so the browser trains the same policy the Python
// reference implementation documents.

import {
  Action, MOVES, applyAction, directionBetween, defaultLabel,
  VacuumEnvironment, WorldModel, GridLayout, VacuumScenario, randomScenario,
} from "./core.js";
import { rng as makeRng } from "./rng.js";

// ---------------------------------------------------------------------------
// Q-table (learning/q_learning.py)
// ---------------------------------------------------------------------------

/** A sparse table of action values; unseen state-action pairs are 0. */
export class QTable {
  constructor() {
    this._values = new Map(); // stateKey -> Map(action -> value)
    this.visits = new Map(); // stateKey -> count
    this.updates = 0;
  }

  value(state, action) {
    const row = this._values.get(state);
    return row === undefined ? 0.0 : (row.get(action) ?? 0.0);
  }

  values(state, actions) {
    const row = this._values.get(state);
    if (row === undefined) return actions.map(() => 0.0);
    return actions.map((a) => row.get(a) ?? 0.0);
  }

  bestValue(state, actions) {
    const values = this.values(state, actions);
    return values.length ? Math.max(...values) : 0.0;
  }

  bestActions(state, actions) {
    const values = this.values(state, actions);
    const best = Math.max(...values);
    return actions.filter((a, i) => values[i] === best);
  }

  update(state, action, reward, nextState, nextActions, { alpha, gamma, terminal }) {
    const future = terminal ? 0.0 : this.bestValue(nextState, nextActions);
    const old = this.value(state, action);
    const tdError = reward + gamma * future - old;
    if (!this._values.has(state)) this._values.set(state, new Map());
    this._values.get(state).set(action, old + alpha * tdError);
    this.visits.set(state, (this.visits.get(state) ?? 0) + 1);
    this.updates += 1;
    return tdError;
  }

  get size() {
    return this._values.size;
  }

  has(state) {
    return this._values.has(state);
  }

  states() {
    return [...this._values.keys()];
  }

  get entries() {
    let total = 0;
    for (const row of this._values.values()) total += row.size;
    return total;
  }
}

/** Pick an action; returns [action, explored]. */
export function epsilonGreedy(table, state, actions, epsilon, r) {
  if (actions.length === 0) throw new Error("there are no actions to choose from");
  if (r.random() < epsilon) return [r.choice(actions), true];
  return [r.choice(table.bestActions(state, actions)), false];
}

/** Linearly anneal epsilon over the first `decay` fraction of training. */
export function linearEpsilon(episode, episodes, start, end, decay) {
  const horizon = Math.max(1.0, decay * episodes);
  const fraction = Math.min(1.0, episode / horizon);
  return start + (end - start) * fraction;
}

// ---------------------------------------------------------------------------
// State encoders (learning/encoders.py)
// ---------------------------------------------------------------------------

export const VACUUM_ACTIONS = [...MOVES, Action.SUCK];
const MAX_EXACT_ROOMS = 12;

export class ExactLayoutEncoder {
  static key = "exact";
  static title = "Exact layout state";

  constructor(layout, start, labeler = null) {
    this.key = ExactLayoutEncoder.key;
    this.title = ExactLayoutEncoder.title;
    this.rooms = [...layout.reachableFrom(start)].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (this.rooms.length > MAX_EXACT_ROOMS) {
      throw new Error(`the exact state representation supports at most ${MAX_EXACT_ROOMS} rooms; use the local-feature representation`);
    }
    this._index = new Map(this.rooms.map((room, i) => [`${room[0]},${room[1]}`, i]));
    this.label = labeler ?? ((cell) => layout.label(cell));
  }

  encode(percept, model) {
    let mask = 0;
    for (let i = 0; i < this.rooms.length; i++) {
      const room = this.rooms[i];
      if (model.confirmedClean(room)) mask |= 1 << i;
    }
    const positionIndex = this._index.get(`${percept.position[0]},${percept.position[1]}`) ?? -1;
    return `${positionIndex}:${mask}:${percept.cells[`${percept.position[0]},${percept.position[1]}`].dirt_level > 0 ? 1 : 0}`;
  }

  describe(state) {
    const [position, mask, dirty] = state.split(":").map(Number);
    const room = position < 0 ? "outside the trained rooms" : this.label(this.rooms[position]);
    const clean = this.rooms.filter((_, i) => (mask >> i) & 1).map((r) => this.label(r));
    return `in ${room}; ${clean.length}/${this.rooms.length} rooms confirmed clean (${clean.join(", ") || "none"}); current room ${dirty ? "dirty" : "clean"}`;
  }

  columns(state) {
    const [position, mask, dirty] = state.split(":").map(Number);
    const clean = this.rooms.filter((_, i) => (mask >> i) & 1).map((r) => this.label(r));
    return {
      Room: position < 0 ? "outside" : this.label(this.rooms[position]),
      "Room is": dirty ? "dirty" : "clean",
      "Confirmed clean": `${clean.length}/${this.rooms.length}: ${clean.join(" ") || "-"}`,
    };
  }
}

export class LocalFeatureEncoder {
  static key = "local";
  static title = "Local-feature state (transferable)";

  constructor(labeler = defaultLabel) {
    this.key = LocalFeatureEncoder.key;
    this.title = LocalFeatureEncoder.title;
    this.label = labeler;
  }

  encode(percept, model) {
    const here = percept.position;
    const exits = new Map(model.neighbors(here).map(([move, cell]) => [move, cell]));
    const neighbours = MOVES.map((move) =>
      !exits.has(move) ? "W" : (model.needsAttention(exits.get(move)) ? "P" : "C")
    ).join("");
    const route = model.path(here, (p) => !(p[0] === here[0] && p[1] === here[1]) && model.needsAttention(p));
    const guidance = route && route.length ? directionBetween(here, route[0]) : "-";
    return `${percept.cells[`${here[0]},${here[1]}`].dirt_level > 0 ? 1 : 0}:${neighbours}:${guidance}`;
  }

  describe(state) {
    const [dirty, neighbours, guidance] = state.split(":");
    const words = { W: "wall", C: "checked", P: "pending" };
    const around = MOVES.map((move, i) => `${move} ${words[neighbours[i]]}`).join(", ");
    const heading = guidance === "-" ? "none" : guidance;
    return `current room ${dirty === "1" ? "dirty" : "clean"}; neighbours: ${around}; nearest pending room lies ${heading}`;
  }

  columns(state) {
    const [dirty, neighbours, guidance] = state.split(":");
    const symbols = { W: "#", C: "✓", P: "●" };
    return {
      Room: dirty === "1" ? "dirty" : "clean",
      "Neighbours ↑→↓←": [...neighbours].map((f) => symbols[f]).join(" "),
      "Pending lies": guidance === "-" ? "-" : guidance,
    };
  }
}

// ---------------------------------------------------------------------------
// Training and evaluation (learning/vacuum_training.py)
// ---------------------------------------------------------------------------

export const REWARD_MODEL = {
  clean_dirt: 10.0,
  wasted_suck: -2.0,
  move_per_energy: -1.0,
  bump: -5.0,
  new_clean_room: 2.0,
  completion: 20.0,
};

export function rewardFor(result, newlyClean, completed) {
  let total = REWARD_MODEL.new_clean_room * newlyClean;
  if (result.action === Action.SUCK) {
    total += result.dirt_removed ? REWARD_MODEL.clean_dirt * result.dirt_removed : REWARD_MODEL.wasted_suck;
  } else if (isMoveAction(result.action)) {
    total += result.bumped ? REWARD_MODEL.bump : REWARD_MODEL.move_per_energy * result.energy;
  }
  if (completed) total += REWARD_MODEL.completion;
  return total;
}

function isMoveAction(action) {
  return MOVES.includes(action);
}

export const TRAINING_CONFIG = {
  episodes: 3000,
  alpha: 0.2,
  gamma: 0.95,
  epsilon_start: 1.0,
  epsilon_end: 0.05,
  epsilon_decay: 0.7,
  max_steps: 120,
  dirt_probability: 0.5,
  seed: 7,
  evaluate_every: 100,
  evaluation_episodes: 40,
};

/** Run one episode, updating `table` in place when `learn` is true. */
export function runEpisode(table, scenario, encoder, { epsilon, r, maxSteps, learn, alpha, gamma, episode }) {
  const env = new VacuumEnvironment(scenario);
  const model = new WorldModel();
  const percept = env.sense();
  model.update(percept);
  let done = model.reachableAttention().length === 0;
  let state = encoder.encode(percept, model);
  const clean = new Set([...model.cells.keys()].filter((k) => model.confirmedClean(k.split(",").map(Number))));
  let totalReward = 0.0;
  let steps = 0;
  while (!done && steps < maxSteps) {
    const [action, _explored] = epsilonGreedy(table, state, VACUUM_ACTIONS, epsilon, r);
    const result = env.execute(action);
    steps += 1;
    const nextPercept = env.sense();
    model.update(nextPercept);
    const newly = [...model.cells.keys()].filter((k) => !clean.has(k) && model.confirmedClean(k.split(",").map(Number)));
    newly.forEach((k) => clean.add(k));
    done = model.reachableAttention().length === 0;
    const reward = rewardFor(result, newly.length, done);
    const nextState = encoder.encode(nextPercept, model);
    if (learn) {
      table.update(state, action, reward, nextState, VACUUM_ACTIONS, { alpha, gamma, terminal: done });
    }
    totalReward += reward;
    state = nextState;
    if (!result.success && !result.bumped) break; // battery exhausted
  }
  return { episode, reward: totalReward, steps, energy: env.energyUsed, completed: done, epsilon };
}

/** Greedy (epsilon = 0) performance on fixed scenarios, without learning. */
export function evaluate(table, scenarios, encoderFor, { maxSteps, seed = 12345, episode = 0 }) {
  const stats = scenarios.map((scenario, i) =>
    runEpisode(table, scenario, encoderFor(scenario), {
      epsilon: 0.0,
      r: makeRng(`eval:${seed}:${i}`),
      maxSteps,
      learn: false,
    })
  );
  const n = stats.length;
  const finished = stats.filter((s) => s.completed).map((s) => s.steps);
  return {
    episode,
    completion_rate: finished.length / n,
    mean_reward: stats.reduce((sum, s) => sum + s.reward, 0) / n,
    mean_steps: stats.reduce((sum, s) => sum + s.steps, 0) / n,
    mean_energy: stats.reduce((sum, s) => sum + s.energy, 0) / n,
    steps_when_completed: finished.length ? finished.reduce((a, b) => a + b, 0) / finished.length : null,
  };
}

/** The same building with freshly drawn dirt (at least one dirty room). */
export function randomDirt(scenario, r, probability) {
  const rooms = [...scenario.layout.reachableFrom(scenario.start)].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const top = Math.max(1, ...scenario.dirt.values());
  const dirt = {};
  for (const room of rooms) {
    if (r.random() < probability) dirt[`${room[0]},${room[1]}`] = r.randint(1, top);
  }
  if (Object.keys(dirt).length === 0 && probability > 0) {
    const fallback = r.choice(rooms);
    dirt[`${fallback[0]},${fallback[1]}`] = 1;
  }
  return scenario.withDirt(dirt);
}

/** Train a Q-table; returns { table, history }. */
export function train(scenarioSource, encoderFor, evaluationScenarios, config, onProgress = null) {
  const table = new QTable();
  const history = { episodes: [], evaluations: [], seconds: 0.0 };
  const scenarioRng = makeRng(`train-scenarios:${config.seed}`);
  const actionRng = makeRng(`train-actions:${config.seed}`);
  const started = performance.now();

  const checkpoint = (episode) => {
    history.evaluations.push(evaluate(table, evaluationScenarios, encoderFor, { maxSteps: config.max_steps, episode }));
  };

  checkpoint(0); // performance before any learning
  for (let episode = 1; episode <= config.episodes; episode++) {
    const scenario = scenarioSource(episode, scenarioRng);
    const epsilon = linearEpsilon(episode - 1, config.episodes, config.epsilon_start, config.epsilon_end, config.epsilon_decay);
    history.episodes.push(
      runEpisode(table, scenario, encoderFor(scenario), {
        epsilon,
        r: actionRng,
        maxSteps: config.max_steps,
        learn: true,
        alpha: config.alpha,
        gamma: config.gamma,
        episode,
      })
    );
    if (config.evaluate_every && episode % config.evaluate_every === 0) checkpoint(episode);
    if (onProgress && (episode % 50 === 0 || episode === config.episodes)) onProgress(episode / config.episodes);
  }
  if (!history.evaluations.length || history.evaluations[history.evaluations.length - 1].episode !== config.episodes) {
    checkpoint(config.episodes);
  }
  history.seconds = (performance.now() - started) / 1000.0;
  return [table, history];
}

/** A trained Q-table together with everything needed to reuse it. */
export class LearnedPolicy {
  constructor({ table, representation, config, history, evaluationScenarios, trainingScenario = null }) {
    this.table = table;
    this.representation = representation;
    this.config = config;
    this.history = history;
    this.evaluationScenarios = evaluationScenarios;
    this.trainingScenario = trainingScenario;
  }

  encoderFor(scenario, labeler = null) {
    if (this.representation === "exact") {
      const base = this.trainingScenario;
      return new ExactLayoutEncoder(base.layout, base.start, labeler ?? ((cell) => base.layout.label(cell)));
    }
    return new LocalFeatureEncoder(labeler ?? ((cell) => scenario.layout.label(cell)));
  }

  supports(scenario) {
    if (this.representation !== "exact") return true;
    const base = this.trainingScenario;
    return (
      scenario.layout.rows === base.layout.rows &&
      scenario.layout.cols === base.layout.cols &&
      scenario.layout.obstacles.size === base.layout.obstacles.size &&
      scenario.layout.walls.size === base.layout.walls.size &&
      scenario.start[0] === base.start[0] &&
      scenario.start[1] === base.start[1] &&
      scenario.sensor === base.sensor
    );
  }

  makeAgent({ labeler = defaultLabel, seed = 0 } = {}) {
    const encoder = this.representation === "exact" ? this.encoderFor(this.trainingScenario, labeler) : new LocalFeatureEncoder(labeler);
    const note = `${this.config.episodes.toLocaleString()} episodes, ${this.table.updates.toLocaleString()} Q-updates, ${encoder.title.toLowerCase()}`;
    return { table: this.table, encoder, epsilon: 0.0, seed, labeler, trainingNote: note };
  }

  beforeAfter() {
    return [this.history.evaluations[0], this.history.evaluations[this.history.evaluations.length - 1]];
  }

  summary() {
    const [before, after] = this.beforeAfter();
    return {
      representation: this.representation,
      states: this.table.size,
      q_values: this.table.entries,
      q_updates: this.table.updates,
      training_seconds: Math.round(this.history.seconds * 100) / 100,
      before,
      after,
      config: this.config,
    };
  }
}

/** Train on one building with random dirt each episode (exact state). */
export function trainExactPolicy(scenario, config = null, onProgress = null) {
  const config_ = config ?? { ...TRAINING_CONFIG };
  const encoder = new ExactLayoutEncoder(scenario.layout, scenario.start);
  const evaluationRng = makeRng(`held-out:${config_.seed}`);
  const heldOut = Array.from({ length: config_.evaluation_episodes }, () =>
    randomDirt(scenario, evaluationRng, config_.dirt_probability)
  );
  const [table, history] = train(
    (_episode, rng_) => randomDirt(scenario, rng_, config_.dirt_probability),
    () => encoder,
    heldOut,
    config_,
    onProgress
  );
  return new LearnedPolicy({ table, representation: "exact", config: config_, history, evaluationScenarios: heldOut, trainingScenario: scenario });
}

export const TRAINING_SIZES = [[3, 4], [4, 4], [5, 5], [4, 6]];
const TRAINING_SEED_BASE = 100000;
const HELD_OUT_SEED_BASE = 900000;

/** One reproducible random training building (same generator as Python). */
function randomBuilding(seed, dirtProbability, sensor) {
  const [rows, cols] = TRAINING_SIZES[seed % TRAINING_SIZES.length];
  return randomScenario({
    rows,
    cols,
    obstacleDensity: 0.2,
    dirtDensity: dirtProbability,
    carpetDensity: 0.15,
    seed,
    sensor,
  });
}

/** Train on random buildings; evaluate on buildings never seen in training. */
export function trainLocalPolicy(config = null, sensor = "local", onProgress = null) {
  const config_ = config ?? { ...TRAINING_CONFIG, episodes: 1500, max_steps: 150 };
  const heldOut = Array.from({ length: config_.evaluation_episodes }, (_, i) =>
    randomBuilding(HELD_OUT_SEED_BASE + config_.seed * 1000 + i, config_.dirt_probability, sensor)
  );
  const [table, history] = train(
    (episode) => randomBuilding(TRAINING_SEED_BASE + config_.seed * 10000 + episode, config_.dirt_probability, sensor),
    (scenario) => new LocalFeatureEncoder((cell) => scenario.layout.label(cell)),
    heldOut,
    config_,
    onProgress
  );
  return new LearnedPolicy({ table, representation: "local", config: config_, history, evaluationScenarios: heldOut, trainingScenario: null });
}
