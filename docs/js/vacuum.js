// The five agent architectures and the simulation loop for Practical Exercise 1.
// Faithful ports of src/aial/agents/{simple_reflex,model_based,goal_based,
// utility_based,learning_agent}.py and src/aial/vacuum/simulation.py.

import {
  Action, MOVES, applyAction, directionBetween, defaultLabel, isMove,
  VacuumEnvironment, VacuumScenario, WorldModel, describePercept,
} from "./core.js";
import { VACUUM_ACTIONS, epsilonGreedy } from "./qlearning.js";
import { rng as makeRng } from "./rng.js";

const cellKey = (position) => `${position[0]},${position[1]}`;

/** Compare two positions: row first, then column. */
function cmpPos(a, b) {
  return a[0] - b[0] || a[1] - b[1];
}

// ---------------------------------------------------------------------------
// Agent 1: simple reflex (agents/simple_reflex.py)
// ---------------------------------------------------------------------------

const REFLEX_RULES = [
  ["IF status = Dirty", "THEN Suck"],
  ["IF status = Clean AND an exit is open", "THEN Move through an open exit"],
  ["IF status = Clean AND no exit is open", "THEN Stop"],
];

export class SimpleReflexAgent {
  static kind = "simple_reflex";
  static name = "Simple Reflex Agent";

  constructor({ policy = "random", seed = 0, labeler = defaultLabel } = {}) {
    if (policy !== "random" && policy !== "fixed") throw new Error("policy must be 'random' or 'fixed'");
    this.kind = SimpleReflexAgent.kind;
    this.name = SimpleReflexAgent.name;
    this.label = labeler;
    this.policy = policy;
    this.seed = seed;
    this.objective = "React to the current percept using condition-action rules (no goal).";
    this.reset();
  }

  reset() {
    this._rng = makeRng(`reflex:${this.seed}`);
  }

  perceive() {}

  decide(percept) {
    const moves = percept.cells[cellKey(percept.position)].open_moves ?? [];
    const available = [...moves, Action.SUCK, Action.STOP];
    let action;
    let rule;
    let reason;
    const dirty = percept.cells[cellKey(percept.position)].dirt_level > 0;
    if (dirty) {
      action = Action.SUCK;
      rule = "IF status = Dirty THEN Suck";
      reason = "The dirt sensor reports the current room as dirty, so rule 1 fires.";
    } else if (moves.length) {
      if (this.policy === "random") {
        action = this._rng.choice(moves);
        rule = "IF status = Clean THEN Move (random open exit)";
        reason = `The room is clean, so rule 2 fires: pick one of ${moves.length} open exits at random (${action}).`;
      } else {
        action = ["RIGHT", "DOWN", "LEFT", "UP"].find((m) => moves.includes(m));
        rule = "IF status = Clean THEN Move (first open of RIGHT, DOWN, LEFT, UP)";
        reason = `The room is clean, so rule 2 fires: ${action} is the first open exit in the fixed priority order.`;
      }
    } else {
      action = Action.STOP;
      rule = "IF status = Clean AND no exit THEN Stop";
      reason = "The room is clean and every exit is blocked, so rule 3 fires.";
    }

    const candidates = REFLEX_RULES.map(([condition, effect], index) => ({
      label: `${condition} ${effect}`,
      action,
      selected:
        (index === 0 && dirty) ||
        (index === 1 && !dirty && moves.length > 0) ||
        (index === 2 && !dirty && moves.length === 0),
    }));
    return {
      action,
      rule,
      observation: describePercept(percept, this.label),
      knowledge: "Only the current percept. No memory of earlier rooms is kept.",
      objective: this.objective,
      available_actions: available,
      reason,
      next_consideration: "The next percept alone. It has no plan and no history.",
      candidates,
      plan: [],
    };
  }

  get model() {
    return null;
  }

  internalState() {
    return { memory: "none", policy: this.policy };
  }
}

// ---------------------------------------------------------------------------
// Agent 2: model-based reflex (agents/model_based.py)
// ---------------------------------------------------------------------------

const MODEL_RULES = [
  "R1: IF current room is dirty THEN Suck",
  "R2: IF a neighbouring room is known dirty THEN move there",
  "R3: IF a neighbouring room is unexplored THEN explore it",
  "R4: IF no neighbour needs attention THEN backtrack along the movement history",
  "R5: IF rooms still need checking but the history is exhausted THEN go to the least-visited neighbour",
  "R6: IF no discovered room needs attention THEN Stop",
];

export class ModelBasedReflexAgent {
  static kind = "model_based";
  static name = "Model-Based Reflex Agent";

  constructor(labeler = defaultLabel) {
    this.kind = ModelBasedReflexAgent.kind;
    this.name = ModelBasedReflexAgent.name;
    this.label = labeler;
    this.objective = "Keep every discovered room checked and clean, using remembered state.";
    this.reset();
  }

  reset() {
    this._model = new WorldModel(this.label);
    this._trail = []; // backtracking stack
  }

  perceive(percept) {
    this._model.update(percept);
  }

  get model() {
    return this._model;
  }

  decide(percept) {
    const model = this._model;
    const here = percept.position;
    const neighbours = model.neighbors(here);
    const dirtyNear = neighbours.filter(([, c]) => (model.dirt(c) ?? 0) > 0);
    const unexploredNear = neighbours.filter(([, c]) => !model.explored(c));
    const pending = model.reachableAttention();
    const dirty = percept.cells[cellKey(here)].dirt_level > 0;

    let action;
    let fired;
    let reason;
    if (dirty) {
      action = Action.SUCK;
      fired = 0;
      reason = "R1: the current room is dirty.";
    } else if (pending.length === 0) {
      action = Action.STOP;
      fired = 5;
      reason = "R6: the model holds no reachable room that is dirty or unexplored.";
    } else if (dirtyNear.length) {
      const [a, target] = dirtyNear[0];
      this._trail.push(here);
      action = a;
      fired = 1;
      reason = `R2: the model says neighbouring room ${this.label(target)} is dirty.`;
    } else if (unexploredNear.length) {
      const [a, target] = unexploredNear[0];
      this._trail.push(here);
      action = a;
      fired = 2;
      reason = `R3: neighbouring room ${this.label(target)} has not been explored yet.`;
    } else {
      const retrace = this._retrace(here, neighbours);
      action = retrace[0];
      fired = retrace[1];
      reason = retrace[2];
    }

    const available = [...(percept.cells[cellKey(here)].open_moves ?? []), Action.SUCK, Action.STOP];
    const candidates = MODEL_RULES.map((rule, index) => ({ label: rule, action, selected: index === fired }));
    const visited = [...model.cells.values()].filter((c) => c.visits > 0).length;
    let knowledge =
      `${model.cells.size} rooms discovered, ${visited} visited, ` +
      `${model.knownDirty().length} known dirty, ` +
      `${[...model.cells.values()].filter((c) => !c.explored).length} unexplored. ` +
      `Backtrack trail length: ${this._trail.length}.`;
    if (model.changes.length) knowledge += " Latest model changes: " + model.changes.slice(0, 4).join("; ") + ".";
    let nextConsideration;
    if (action === Action.STOP) nextConsideration = "Nothing further unless the environment changes.";
    else if (action === Action.SUCK) nextConsideration = "Re-check this room, then look for unchecked or dirty neighbours.";
    else nextConsideration = `Sense ${this.label(applyAction(action, here))} and update the model before choosing again.`;
    return {
      action,
      rule: MODEL_RULES[fired],
      observation: describePercept(percept, this.label),
      knowledge,
      objective: this.objective,
      available_actions: available,
      reason,
      next_consideration: nextConsideration,
      candidates,
      plan: [],
    };
  }

  _retrace(here, neighbours) {
    const openCells = new Map(neighbours.map(([move, cell]) => [cellKey(cell), move]));
    while (this._trail.length) {
      const previous = this._trail.pop();
      if (openCells.has(cellKey(previous))) {
        return [
          directionBetween(here, previous),
          3,
          `R4: no neighbour needs attention, so retrace to ${this.label(previous)}.`,
        ];
      }
    }
    if (neighbours.length) {
      const [move, cell] = neighbours.slice().sort((a, b) => {
        const va = this._model.cells.get(cellKey(a[1]))?.visits ?? 0;
        const vb = this._model.cells.get(cellKey(b[1]))?.visits ?? 0;
        return va - vb || cmpPos(a[1], b[1]);
      })[0];
      return [move, 4, `R5: the trail is exhausted; ${this.label(cell)} is the least-visited neighbour.`];
    }
    return [Action.STOP, 5, "R6: there is no open exit."];
  }

  internalState() {
    const state = this._model.summary();
    state.backtrack_trail = this._trail.map((p) => this.label(p));
    return state;
  }
}

// ---------------------------------------------------------------------------
// Agent 3: goal-based (agents/goal_based.py)
// ---------------------------------------------------------------------------

const CLEAN_ALL_GOAL = {
  description: "Every accessible room is explored and clean.",
  isSatisfied: (model) => model.reachableAttention().length === 0,
};

export class GoalBasedAgent {
  static kind = "goal_based";
  static name = "Goal-Based Agent";

  constructor(labeler = defaultLabel, goal = CLEAN_ALL_GOAL) {
    this.kind = GoalBasedAgent.kind;
    this.name = GoalBasedAgent.name;
    this.label = labeler;
    this.goal = goal;
    this.objective = `Goal: ${goal.description}`;
    this.reset();
  }

  reset() {
    this._model = new WorldModel(this.label);
    this._plan = [];
    this._target = null;
    this.replans = 0;
    this.lastReplanReason = "";
  }

  perceive(percept) {
    this._model.update(percept);
  }

  get model() {
    return this._model;
  }

  get plan() {
    return [...this._plan];
  }

  _planProblem(here) {
    if (this._plan.length === 0) return "there is no active plan";
    if (!this._model.needsAttention(this._target)) return `target ${this.label(this._target)} no longer needs attention`;
    const nextCells = this._model.neighbors(here).map(([, cell]) => cellKey(cell));
    if (!nextCells.includes(cellKey(this._plan[0]))) return "the next planned step is blocked";
    return null;
  }

  decide(percept) {
    const model = this._model;
    const here = percept.position;
    if (this._plan.length && this._plan[0][0] === here[0] && this._plan[0][1] === here[1]) {
      this._plan.shift();
    }

    const pending = model.reachableAttention();
    let note = "";
    let action;
    let rule;
    let reason;
    const dirty = percept.cells[cellKey(here)].dirt_level > 0;
    if (dirty) {
      action = Action.SUCK;
      this._plan = [];
      this._target = here;
      rule = "Current room violates the goal: Suck";
      reason = "This room is dirty, so cleaning it is the first step towards the goal.";
    } else if (this.goal.isSatisfied(model)) {
      action = Action.STOP;
      this._plan = [];
      this._target = null;
      const unreachable = model.unreachableAttention();
      rule = "Goal satisfied: Stop";
      reason = "The goal test succeeds: no reachable room is dirty or unexplored.";
      if (unreachable.length) {
        reason += " Some discovered rooms cannot be reached: " + unreachable.map((p) => this.label(p)).join(", ") + ".";
      }
    } else {
      const problem = this._planProblem(here);
      if (problem) {
        const route = model.path(here, (p) => !(p[0] === here[0] && p[1] === here[1]) && model.needsAttention(p));
        this._plan = route ?? [];
        this._target = this._plan.length ? this._plan[this._plan.length - 1] : null;
        this.replans += 1;
        this.lastReplanReason = problem;
        note = `Replanned because ${problem}. `;
      }
      const nextCell = this._plan[0];
      action = directionBetween(here, nextCell);
      rule = "Follow the plan towards the nearest goal-violating room";
      const steps = [here, ...this._plan].map((p) => this.label(p)).join(" -> ");
      reason = `${note}Breadth-first search over the model gives the shortest route to ${this.label(this._target)}: ${steps}. Take the first step.`;
    }

    const distances = model.distances(here);
    const nearest = pending
      .slice()
      .sort((a, b) => (distances.get(cellKey(a)) ?? 0) - (distances.get(cellKey(b)) ?? 0) || cmpPos(a, b))
      .slice(0, 6);
    const candidates = nearest.map((p) => ({
      label: `Head to ${this.label(p)} (${model.explored(p) ? model.status(p) : "unexplored"})`,
      action,
      detail: `${distances.get(cellKey(p)) ?? 0} move${(distances.get(cellKey(p)) ?? 0) === 1 ? "" : "s"} away`,
      selected: p[0] === this._target?.[0] && p[1] === this._target?.[1],
    }));
    const knowledge =
      `${model.cells.size} rooms discovered. Goal test: ${pending.length} reachable room(s) still dirty or unexplored.`;
    let nextConsideration;
    if (action === Action.STOP) nextConsideration = "Nothing: the goal has been reached.";
    else if (action === Action.SUCK) nextConsideration = "Test the goal again, then plan a route to the next room.";
    else {
      const upcoming = this._plan.slice(1);
      nextConsideration = upcoming.length
        ? "Continue the plan to " + upcoming.map((p) => this.label(p)).join(" -> ") + ", checking each step stays valid."
        : `Check ${this.label(this._target)} on arrival.`;
    }
    return {
      action,
      rule,
      observation: describePercept(percept, this.label),
      knowledge,
      objective: this.objective,
      available_actions: [...(percept.cells[cellKey(here)].open_moves ?? []), Action.SUCK, Action.STOP],
      reason,
      next_consideration: nextConsideration,
      candidates,
      plan: this._plan.length ? [here, ...this._plan] : [],
    };
  }

  internalState() {
    const state = this._model.summary();
    state.goal = this.goal.description;
    state.target = this._target === null ? null : this.label(this._target);
    state.plan = this._plan.map((p) => this.label(p));
    state.replans = this.replans;
    state.last_replan_reason = this.lastReplanReason;
    return state;
  }
}

// ---------------------------------------------------------------------------
// Agent 4: utility-based (agents/utility_based.py)
// ---------------------------------------------------------------------------

const UTILITY_WEIGHTS = {
  Balanced: { cleaning: 10.0, remaining: 20.0, energy: 0.5, movement: 0.5, distance: 0.2, time: 0.2 },
  Thorough: { cleaning: 10.0, remaining: 200.0, energy: 0.2, movement: 0.2, distance: 0.1, time: 0.1 },
  EnergySaver: { cleaning: 10.0, remaining: 2.0, energy: 1.5, movement: 1.5, distance: 0.2, time: 0.2 },
};

const SUCK_ENERGY = 2.0;

export class UtilityBasedAgent {
  static kind = "utility_based";
  static name = "Utility-Based Agent";

  constructor(weightsName = "Balanced", labeler = defaultLabel) {
    this.kind = UtilityBasedAgent.kind;
    this.name = UtilityBasedAgent.name;
    this.label = labeler;
    this.weightsName = weightsName;
    this.weights = UTILITY_WEIGHTS[weightsName] ?? UTILITY_WEIGHTS.Balanced;
    this.objective = "Maximise expected utility: clean a lot while spending little.";
    this.reset();
  }

  reset() {
    this._model = new WorldModel(this.label);
    this._target = null;
    this._firstSeen = new Map();
  }

  perceive(percept) {
    this._model.update(percept);
    for (const [key, observation] of Object.entries(percept.cells)) {
      if (!this._firstSeen.has(key)) this._firstSeen.set(key, observation.dirt_level);
    }
  }

  get model() {
    return this._model;
  }

  dirtPrior() {
    const levels = [...this._firstSeen.values()].filter((level) => level > 0);
    const probability = (levels.length + 1) / (this._firstSeen.size + 2);
    const meanLevel = levels.length ? levels.reduce((a, b) => a + b, 0) / levels.length : 1.0;
    return [probability, meanLevel];
  }

  revealRate() {
    const explored = [...this._model.cells.values()].filter((c) => c.explored).length;
    return (this._model.cells.size - 1) / Math.max(1, explored);
  }

  expectedDirt(position) {
    const [probability, meanLevel] = this.dirtPrior();
    const level = this._model.dirt(position);
    const own = level === null ? probability * meanLevel : level;
    let revealed = 0.0;
    if (!this._model.explored(position)) revealed = this.revealRate() * probability * meanLevel;
    return [own, revealed];
  }

  evaluate(percept) {
    const w = this.weights;
    const model = this._model;
    const { cost, moves, parent } = model.cheapestRoutes(percept.position);
    const pending = model.reachableAttention();
    const beliefs = new Map(pending.map((room) => [room, this.expectedDirt(room)]));
    const expectedTotal = [...beliefs.values()].reduce((sum, [own, revealed]) => sum + own + revealed, 0);
    const options = [];
    for (const [room, [own, revealed]] of beliefs) {
      const movement = cost.get(cellKey(room)) ?? 0;
      const distance = moves.get(cellKey(room)) ?? 0;
      const energy = movement + own * SUCK_ENERGY;
      const duration = distance + own;
      const utility =
        w.cleaning * (own + revealed) -
        w.remaining * (expectedTotal - own - revealed) -
        w.movement * movement -
        w.energy * energy -
        w.distance * distance -
        w.time * duration;
      let feasible = true;
      if (percept.battery_remaining != null) {
        feasible = movement + (model.dirt(room) ? SUCK_ENERGY : 0.0) <= percept.battery_remaining + 1e-9;
      }
      options.push({
        target: room, own_dirt: own, revealed_dirt: revealed, movement, moves: distance,
        energy, time: duration, utility, feasible,
      });
    }
    return [options, -w.remaining * expectedTotal, parent];
  }

  decide(percept) {
    const here = percept.position;
    const w = this.weights;
    const [options, stopUtility, parents] = this.evaluate(percept);
    const feasible = options.filter((o) => o.feasible);
    // Python: sorted by (-utility, target != current target, moves, target).
    // Positions must be compared by value, never by array identity.
    const isCurrentTarget = (o) =>
      this._target !== null && o.target[0] === this._target[0] && o.target[1] === this._target[1];
    feasible.sort(
      (a, b) =>
        (b.utility - a.utility) ||
        (Number(!isCurrentTarget(a)) - Number(!isCurrentTarget(b))) ||
        (a.moves - b.moves) ||
        cmpPos(a.target, b.target)
    );
    const best = feasible.length ? feasible[0] : null;

    let action;
    let chosen = null;
    let rule;
    let reason;
    let plan = [];
    const current = feasible.find((o) => o.target[0] === here[0] && o.target[1] === here[1]);
    if (percept.cells[cellKey(here)].dirt_level > 0 && current) {
      action = Action.SUCK;
      chosen = here;
      rule = "Clean the current room first (it dominates leaving and returning)";
      reason = `U(clean here) = ${current.utility.toFixed(2)} (stopping: ${stopUtility.toFixed(2)}). Going elsewhere and returning later would remove the same dirt with strictly more movement, so that option is discarded.`;
    } else if (!best || stopUtility >= best.utility) {
      action = Action.STOP;
      chosen = null;
      rule = "Stop: no option has higher utility than stopping";
      reason = best
        ? `U(stop) = ${stopUtility.toFixed(2)} is at least as high as the best target ${this.label(best.target)} with U = ${best.utility.toFixed(2)}.`
        : "There is no reachable pending room left to evaluate.";
    } else {
      chosen = best.target;
      const total = options.reduce((sum, o) => sum + o.own_dirt + o.revealed_dirt, 0);
      const leftBehind = total - (best.own_dirt + best.revealed_dirt);
      const route = [best.target];
      while (parents.get(cellKey(route[route.length - 1])) && !(parents.get(cellKey(route[route.length - 1]))[0] === here[0] && parents.get(cellKey(route[route.length - 1]))[1] === here[1])) {
        route.push(parents.get(cellKey(route[route.length - 1])));
      }
      route.reverse();
      action = directionBetween(here, route[0]);
      plan = [here, ...route];
      rule = "Move towards the highest-utility room";
      reason =
        `${this.label(best.target)} has the highest utility U = ${w.cleaning}x${(best.own_dirt + best.revealed_dirt).toFixed(2)} ` +
        `- ${w.remaining}x${leftBehind.toFixed(2)} left - ${w.movement}x${best.movement} ` +
        `- ${w.energy}x${best.energy.toFixed(2)} - ${w.distance}x${best.moves} - ${w.time}x${best.time.toFixed(2)} = ${best.utility.toFixed(2)} (stopping: ${stopUtility.toFixed(2)}).`;
    }
    this._target = chosen;

    const shown = [...options].sort((a, b) => b.utility - a.utility).slice(0, 6);
    if (chosen && !shown.some((o) => o.target[0] === chosen[0] && o.target[1] === chosen[1])) {
      shown.push(options.find((o) => o.target[0] === chosen[0] && o.target[1] === chosen[1]));
    }
    const candidates = shown.map((o) => ({
      label: `Go to and clean ${this.label(o.target)}`,
      action,
      score: Math.round(o.utility * 100) / 100,
      detail:
        `C=${o.own_dirt.toFixed(2)}+${o.revealed_dirt.toFixed(2)} revealed M=${o.movement} ` +
        `D=${o.moves} E=${o.energy.toFixed(2)} T=${o.time.toFixed(2)}` +
        (o.feasible ? "" : " (not enough battery)"),
      selected: o.target[0] === chosen?.[0] && o.target[1] === chosen?.[1],
    }));
    candidates.push({
      label: "Stop",
      action: Action.STOP,
      score: Math.round(stopUtility * 100) / 100,
      detail: "penalty for dirt left behind",
      selected: action === Action.STOP,
    });
    const [probability, meanLevel] = this.dirtPrior();
    const knowledge =
      `${this._model.cells.size} rooms discovered; ${options.length} pending. Estimated dirt ` +
      `probability of an unseen room: ${probability.toFixed(2)} (mean level ${meanLevel.toFixed(2)}); ` +
      `an unexplored room reveals about ${this.revealRate().toFixed(1)} more. ` +
      `Energy used so far: ${percept.energy_used}.`;
    let nextConsideration;
    if (action === Action.STOP) nextConsideration = "Nothing further unless new information changes the utilities.";
    else if (action === Action.SUCK) nextConsideration = "Re-score all pending rooms from this position.";
    else nextConsideration = `After moving, re-score every option; continue to ${this.label(chosen)} if it remains the best.`;
    return {
      action,
      rule,
      observation: describePercept(percept, this.label),
      knowledge,
      objective: this.objective,
      available_actions: [...(percept.cells[cellKey(here)].open_moves ?? []), Action.SUCK, Action.STOP],
      reason,
      next_consideration: nextConsideration,
      candidates,
      plan: plan.length ? plan : [],
    };
  }

  internalState() {
    const state = this._model.summary();
    const [probability, meanLevel] = this.dirtPrior();
    state.weights = this.weights;
    state.weights_profile = this.weightsName;
    state.dirt_probability_estimate = Math.round(probability * 1000) / 1000;
    state.rooms_revealed_per_exploration = Math.round(this.revealRate() * 1000) / 1000;
    state.mean_dirt_level_estimate = Math.round(meanLevel * 1000) / 1000;
    state.target = this._target === null ? null : this.label(this._target);
    return state;
  }
}

// ---------------------------------------------------------------------------
// Agent 5: learning agent (agents/learning_agent.py)
// ---------------------------------------------------------------------------

export class LearningAgent {
  static kind = "learning";
  static name = "Learning Agent (Q-learning)";

  constructor({ table, encoder, epsilon = 0.0, seed = 0, labeler = defaultLabel, trainingNote = "" } = {}) {
    this.kind = LearningAgent.kind;
    this.name = LearningAgent.name;
    this.label = labeler;
    this.table = table;
    this.encoder = encoder;
    this.epsilon = epsilon;
    this.seed = seed;
    this.trainingNote = trainingNote || (table.size === 0 ? "untrained Q-table" : `${table.updates.toLocaleString()} Q-updates`);
    this.objective = "Maximise the long-run discounted reward learned from experience.";
    this.reset();
  }

  reset() {
    this._model = new WorldModel(this.label);
    this._rng = makeRng(`learner:${this.seed}`);
    this.lastState = null;
  }

  perceive(percept) {
    this._model.update(percept);
  }

  get model() {
    return this._model;
  }

  decide(percept) {
    const model = this._model;
    const observation = describePercept(percept, this.label);
    const available = [...VACUUM_ACTIONS, Action.STOP];
    if (model.reachableAttention().length === 0) {
      return {
        action: Action.STOP,
        rule: "Goal test: no reachable room needs attention",
        observation,
        knowledge: `${model.cells.size} rooms discovered; all reachable ones are clean.`,
        objective: this.objective,
        available_actions: available,
        reason: "The agent's own map shows nothing left to clean, so it halts.",
        next_consideration: "Nothing further; the learned table is kept for next time.",
        candidates: [],
        plan: [],
      };
    }
    const state = this.encoder.encode(percept, model);
    this.lastState = state;
    const values = this.table.values(state, VACUUM_ACTIONS);
    const [action, explored] = epsilonGreedy(this.table, state, VACUUM_ACTIONS, this.epsilon, this._rng);
    const seen = this.table.has(state);
    let rule;
    let reason;
    if (explored) {
      rule = `Explore (epsilon = ${this.epsilon.toFixed(2)}): random action`;
      reason = `An exploratory step was drawn with probability ${this.epsilon.toFixed(2)}.`;
    } else if (!seen) {
      rule = "Unseen state: all Q-values are 0, choose at random";
      reason = "This state never occurred during training, so there is nothing to exploit.";
    } else {
      rule = "Exploit: take the action with the highest learned Q-value";
      reason = `Q(s, ${action}) = ${this.table.value(state, action).toFixed(2)} is the highest learned value in this state.`;
    }
    const candidates = VACUUM_ACTIONS.map((a, i) => ({
      label: a,
      action: a,
      score: Math.round(values[i] * 1000) / 1000,
      detail: "learned Q-value",
      selected: a === action,
    }));
    const visits = this.table.visits.get(state) ?? 0;
    return {
      action,
      rule,
      observation,
      knowledge: `State: ${this.encoder.describe(state)}. Updated ${visits.toLocaleString()} times in training (${this.trainingNote}).`,
      objective: this.objective,
      available_actions: available,
      reason,
      next_consideration: "Encode the next percept into a new state and look up its learned values.",
      candidates,
      plan: [],
    };
  }

  internalState() {
    const state = this._model.summary();
    state.representation = this.encoder.title;
    state.states_in_table = this.table.size;
    state.q_updates = this.table.updates;
    state.epsilon = this.epsilon;
    state.current_state = this.lastState === null ? null : this.encoder.describe(this.lastState);
    return state;
  }
}

// ---------------------------------------------------------------------------
// Simulation loop (vacuum/simulation.py)
// ---------------------------------------------------------------------------

export const DEFAULT_MAX_STEPS = 500;

export class VacuumSimulation {
  constructor(scenario, agent, maxSteps = DEFAULT_MAX_STEPS, stopWhenClean = false) {
    this.scenario = scenario;
    this.agent = agent;
    this.maxSteps = maxSteps;
    this.stopWhenClean = stopWhenClean;
    this.env = new VacuumEnvironment(scenario);
    this.reset();
  }

  reset() {
    this.env.reset();
    this.agent.reset();
    this.records = [];
    this.finishReason = null;
    this._accessibleAtStart = this.env.accessible().size;
    this._initialDirty = this.env.dirtyAccessible().length;
    this._stepsToClean = this.env.isClean() ? 0 : null;
    this._energyToClean = this.env.isClean() ? 0.0 : null;
  }

  get finished() {
    return this.finishReason !== null;
  }

  get lastRecord() {
    return this.records.length ? this.records[this.records.length - 1] : null;
  }

  resume() {
    if (this.finishReason && !this.finishReason.includes("battery")) {
      if (this.env.stepCount >= this.maxSteps) this.maxSteps += DEFAULT_MAX_STEPS;
      this.finishReason = null;
    }
  }

  step() {
    if (this.finished) return null;
    const percept = this.env.sense();
    this.agent.perceive(percept);
    const decision = this.agent.decide(percept);
    const result = this.env.execute(decision.action);
    if (this.agent.feedback) this.agent.feedback(result);
    const record = {
      index: this.records.length + 1,
      percept,
      decision,
      result,
      remaining_dirty: this.env.dirtyAccessible().length,
      energy: this.env.energyUsed,
    };
    this.records.push(record);

    if (this._stepsToClean === null && this.env.isClean()) {
      this._stepsToClean = this.env.stepCount;
      this._energyToClean = this.env.energyUsed;
    }
    if (decision.action === Action.STOP) {
      this.finishReason = "The agent stopped.";
    } else if (!result.success && !result.bumped) {
      this.finishReason = "The battery is exhausted.";
    } else if (this.env.stepCount >= this.maxSteps) {
      this.finishReason = `Step limit of ${this.maxSteps} reached.`;
    } else if (this.stopWhenClean && this.env.isClean()) {
      this.finishReason = "All accessible rooms are clean (halted by the simulator).";
    }
    return record;
  }

  run(maxDecisions = null) {
    let count = 0;
    while (!this.finished && (maxDecisions === null || count < maxDecisions)) {
      this.step();
      count += 1;
    }
    return this;
  }

  metrics() {
    const env = this.env;
    const moves = this.records.filter((r) => isMove(r.result.action));
    const sucks = this.records.filter((r) => r.result.action === Action.SUCK);
    const movements = moves.filter((r) => r.result.success).length;
    const removed = sucks.reduce((sum, r) => sum + r.result.dirt_removed, 0);
    const actions = env.stepCount;
    const visited = env.visited.size;
    return {
      total_rooms: env.layout.freeCells.length,
      accessible_rooms: this._accessibleAtStart,
      initial_dirty_rooms: this._initialDirty,
      rooms_cleaned: env.cleanedRooms.size,
      remaining_dirty_rooms: env.dirtyAccessible().length,
      dirt_units_removed: removed,
      movements,
      bumps: moves.filter((r) => r.result.bumped).length,
      cleaning_actions: sucks.length,
      wasted_cleaning_actions: sucks.filter((r) => r.result.dirt_removed === 0).length,
      energy: env.energyUsed,
      steps: actions,
      visited_rooms: visited,
      complete: env.isClean(),
      agent_declared_done: this.records.length > 0 && this.records[this.records.length - 1].decision.action === Action.STOP,
      steps_to_clean: this._stepsToClean,
      energy_to_clean: this._energyToClean,
      cleaning_efficiency: actions ? removed / actions : 0.0,
      movement_efficiency: movements ? (visited - 1) / movements : 0.0,
      coverage: this._accessibleAtStart ? visited / this._accessibleAtStart : 1.0,
    };
  }

  actionLog() {
    const label = (cell) => this.env.layout.label(cell);
    return this.records.map((r) => ({
      step: r.index,
      room: label(r.result.position_before),
      percept: r.percept.cells[cellKey(r.result.position_before)].dirt_level > 0 ? "Dirty" : "Clean",
      action: r.decision.action,
      rule: r.decision.rule,
      outcome: r.result.message,
      energy: r.energy,
      dirty_left: r.remaining_dirty,
    }));
  }
}
