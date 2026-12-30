// Shared rendering helpers for the AIAL pages. Everything runs locally in the
// browser; no network requests and no build step.

import {
  SimpleReflexAgent, ModelBasedReflexAgent, GoalBasedAgent, UtilityBasedAgent, LearningAgent,
} from "./vacuum.js";

export const AGENT_KINDS = [
  ["simple_reflex", "Simple Reflex"],
  ["model_based", "Model-Based Reflex"],
  ["goal_based", "Goal-Based"],
  ["utility_based", "Utility-Based"],
  ["learning", "Learning (Q-learning)"],
];

export const AGENT_TITLES = Object.fromEntries(AGENT_KINDS);

/** Build one of the five agents for a scenario. `policy` is a LearnedPolicy. */
export function makeAgent(kind, { scenario, policy = null, seed = 1, weights = "Balanced" } = {}) {
  const labeler = (cell) => scenario.layout.label(cell);
  switch (kind) {
    case "simple_reflex":
      return new SimpleReflexAgent({ policy: "random", seed, labeler });
    case "model_based":
      return new ModelBasedReflexAgent(labeler);
    case "goal_based":
      return new GoalBasedAgent(labeler);
    case "utility_based":
      return new UtilityBasedAgent(weights, labeler);
    case "learning":
      if (policy === null) throw new Error("the learning agent needs a trained policy");
      return new LearningAgent(policy.makeAgent({ labeler, seed }));
    default:
      throw new Error(`unknown agent kind ${kind}`);
  }
}

export function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function fmt(value, digits = 1) {
  if (value === null || value === undefined) return "-";
  if (typeof value !== "number") return String(value);
  if (Number.isInteger(value)) return String(value);
  return value.toFixed(digits);
}

/** Wall key identical to GridLayout's internal "r,c|r,c" encoding. */
export function wallKey(a, b) {
  const cmp = a[0] - b[0] || a[1] - b[1];
  const [first, second] = cmp <= 0 ? [a, b] : [b, a];
  return `${first[0]},${first[1]}|${second[0]},${second[1]}`;
}

/** Draw the building as a CSS grid: obstacles, carpets, walls, dirt, agent. */
export function renderVacuumGrid(container, scenario, env = null) {
  const layout = scenario.layout;
  container.innerHTML = "";
  container.style.gridTemplateColumns = `repeat(${layout.cols}, 58px)`;
  const position = env ? env.position : scenario.start;
  const dirt = env ? env.dirt : scenario.dirt;
  for (let r = 0; r < layout.rows; r++) {
    for (let c = 0; c < layout.cols; c++) {
      const cell = [r, c];
      const key = `${r},${c}`;
      const div = document.createElement("div");
      div.className = "vac-cell";
      const obstacle = layout.obstacles.has(key);
      if (obstacle) div.classList.add("obstacle");
      if (layout.carpets.has(key)) div.classList.add("carpet");
      if (r > 0 && layout.walls.has(wallKey(cell, [r - 1, c]))) div.classList.add("wall-up");
      if (r < layout.rows - 1 && layout.walls.has(wallKey(cell, [r + 1, c]))) div.classList.add("wall-down");
      if (c > 0 && layout.walls.has(wallKey(cell, [r, c - 1]))) div.classList.add("wall-left");
      if (c < layout.cols - 1 && layout.walls.has(wallKey(cell, [r, c + 1]))) div.classList.add("wall-right");
      if (!obstacle) {
        const name = document.createElement("span");
        name.className = "room-name";
        name.textContent = layout.label(cell);
        div.appendChild(name);
        const level = dirt.get(key) ?? 0;
        if (level > 0) {
          const badge = document.createElement("span");
          badge.className = "dirt";
          badge.textContent = `Dirt ${level}`;
          div.appendChild(badge);
        }
      }
      if (position && position[0] === r && position[1] === c && !obstacle) {
        const dot = document.createElement("span");
        dot.className = "agent-dot";
        dot.textContent = "A";
        div.appendChild(dot);
      }
      container.appendChild(div);
    }
  }
}

/** Draw a location graph on a canvas, optionally highlighting a route. */
export function drawGraph(canvas, graph, options = {}) {
  const {
    path = [], explored = [], start = null, goal = null, current = null, hiddenEdges = [],
    showCosts = false,
  } = options;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 720;
  const height = Math.max(300, Math.min(500, Math.round(width * 0.6)));
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const nodes = graph.nodes;
  const xs = nodes.map((n) => graph.position(n)[0]);
  const ys = nodes.map((n) => graph.position(n)[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const pad = 54;
  const scale = Math.min(
    (width - 2 * pad) / Math.max(1, maxX - minX),
    (height - 2 * pad) / Math.max(1, maxY - minY)
  );
  const offsetX = (width - (maxX - minX) * scale) / 2;
  const offsetY = (height - (maxY - minY) * scale) / 2;
  const toXY = (name) => {
    const [x, y] = graph.position(name);
    return [offsetX + (x - minX) * scale, offsetY + (y - minY) * scale];
  };

  const onPath = (u, v) => {
    for (let i = 0; i + 1 < path.length; i++) {
      if ((path[i] === u && path[i + 1] === v) || (path[i] === v && path[i + 1] === u)) return true;
    }
    return false;
  };
  const isHidden = (u, v) =>
    hiddenEdges.some(([a, b]) => (a === u && b === v) || (a === v && b === u));

  for (const [u, v] of graph.edges()) {
    const [x1, y1] = toXY(u);
    const [x2, y2] = toXY(v);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    if (onPath(u, v)) {
      ctx.strokeStyle = "#0f766e";
      ctx.lineWidth = 4;
      ctx.setLineDash([]);
    } else if (isHidden(u, v)) {
      ctx.strokeStyle = "#b91c1c";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 5]);
    } else {
      ctx.strokeStyle = "#b6c2cf";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([]);
    }
    ctx.stroke();
    if (showCosts) {
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      const label = String(graph.edgeCost(u, v));
      ctx.font = "10px 'Segoe UI', Arial, sans-serif";
      const w = ctx.measureText(label).width + 6;
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.fillRect(mx - w / 2, my - 7, w, 14);
      ctx.fillStyle = "#1f3a5f";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, mx, my);
    }
  }
  ctx.setLineDash([]);

  const exploredSet = new Set(explored);
  for (const name of nodes) {
    const [x, y] = toXY(name);
    ctx.beginPath();
    ctx.arc(x, y, 11, 0, Math.PI * 2);
    let fill = "#ffffff";
    let stroke = "#1f3a5f";
    if (exploredSet.has(name)) fill = "#e2e8f0";
    if (name === start) { fill = "#15803d"; stroke = "#15803d"; }
    if (name === goal) { fill = "#b91c1c"; stroke = "#b91c1c"; }
    if (name === current) { fill = "#1f3a5f"; stroke = "#1f3a5f"; }
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = stroke;
    ctx.stroke();
    ctx.fillStyle = name === start || name === goal || name === current ? "#ffffff" : "#1c2733";
    ctx.font = "bold 11px 'Segoe UI', Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(name, x, y);
    // Full name below the node for readability on large maps.
    ctx.fillStyle = "#5b6b7b";
    ctx.font = "10px 'Segoe UI', Arial, sans-serif";
    ctx.fillText(name, x, y + 24);
  }
}

/** Simple horizontal bar chart built from divs. */
export function renderBars(container, rows, { valueKey = "value", color = "" } = {}) {
  container.innerHTML = "";
  const max = Math.max(1, ...rows.map((r) => r[valueKey]));
  for (const row of rows) {
    const line = document.createElement("div");
    line.className = "bar-row";
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = row.name;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = `fill ${color}`;
    fill.style.width = `${(row[valueKey] / max) * 100}%`;
    track.appendChild(fill);
    const val = document.createElement("span");
    val.className = "val";
    val.textContent = fmt(row[valueKey]);
    line.append(name, track, val);
    container.appendChild(line);
  }
}

/** Trigger a browser download of a text file (logs, CSV exports). */
export function downloadText(filename, text, mime = "text/plain") {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Render what the agent believes it knows, instead of the ground truth. */
export function renderBeliefGrid(container, scenario, model, position = null) {
  const layout = scenario.layout;
  container.innerHTML = "";
  container.style.gridTemplateColumns = `repeat(${layout.cols}, 58px)`;
  for (let r = 0; r < layout.rows; r++) {
    for (let c = 0; c < layout.cols; c++) {
      const cell = [r, c];
      const key = `${r},${c}`;
      const div = document.createElement("div");
      div.className = "vac-cell";
      const known = model.cells.get(key);
      if (!known) {
        div.classList.add("unknown");
      } else if (model.confirmedClean(cell)) {
        div.classList.add("belief-clean");
      } else if (known.dirt_level > 0) {
        div.classList.add("belief-dirty");
      } else {
        div.classList.add("unknown");
      }
      if (known && known.explored) div.classList.add("belief-explored");
      if (known) {
        const name = document.createElement("span");
        name.className = "room-name";
        name.textContent = layout.label(cell);
        div.appendChild(name);
        const mark = document.createElement("span");
        mark.className = "dirt";
        if (known.dirt_level > 0) mark.textContent = `Dirt ${known.dirt_level}`;
        else if (model.confirmedClean(cell)) mark.textContent = "Clean";
        else mark.textContent = "?";
        div.appendChild(mark);
      }
      if (position && position[0] === r && position[1] === c) {
        const dot = document.createElement("span");
        dot.className = "agent-dot";
        dot.textContent = "A";
        div.appendChild(dot);
      }
      container.appendChild(div);
    }
  }
}

// ---------------------------------------------------------------------------
// Input help text and validation (shared by every page)
// ---------------------------------------------------------------------------

/** What each input is for. Applied automatically on every page that imports this module. */
export const HELP_TEXT = {
  scenario: "Building to clean or compare: a preset floor plan or a reproducible random building.",
  rows: "Number of rows in the random building grid (2 to 8). More rows means a larger building.",
  cols: "Number of columns in the random building grid (2 to 8). More columns means a larger building.",
  seed: "Random seed. The same seed always generates the same building, dirt and training runs.",
  sensor: "What the agent can sense: the current room only, neighbouring rooms as well, or the whole building.",
  agent: "Agent architecture that chooses the actions.",
  weights: "Utility profile: how strongly the utility-based agent values cleaning versus saving energy.",
  battery: "Optional energy limit. Leave blank for unlimited energy; the run ends when the battery is exhausted.",
  spawnRate: "Chance per step that new dirt appears in a random room. 0 means dirt never re-appears.",
  maxSteps: "Maximum number of actions allowed before a run or training episode stops.",
  showBelief: "Compare the ground truth with the map the agent has built from its own percepts.",
  map: "Location graph to search: a preset, an automatically generated environment, an imported map or a working map with picked places.",
  environment: "Type of environment used to generate a connected map automatically: campus, office, hospital or city.",
  locationCount: "Number of named locations to generate (4 to 12). The generator always keeps the graph connected.",
  mapSeed: "Seed for the automatic environment map. The same environment, count and seed produce the same map.",
  generateMap: "Generate a connected map from the selected environment without uploading a file.",
  googlePlace: "Place or address to find with Google Maps. Without an API key, the embedded map uses place search.",
  locationRole: "Choose whether the picked place becomes the route start, destination, or an additional map location.",
  pickGoogleLocation: "Find the place in Google Maps and add it to the current search graph. Interactive click-to-pick requires an API key.",
  algorithm: "Search algorithm used to find the route.",
  heuristic: "A* heuristic estimating the remaining distance. Admissible heuristics keep A* optimal while expanding fewer nodes.",
  start: "Starting location of the route.",
  goal: "Destination location of the route.",
  representation: "State representation: exact layout for one building, or local features that transfer to new buildings.",
  building: "Building used for exact-layout training. Exact states support at most 12 reachable rooms.",
  episodes: "Number of training episodes. Each episode is one cleaning attempt with random exploration.",
  dirtProbability: "Probability that a room starts dirty in each training episode (0.1 to 1).",
  evaluateEvery: "Run held-out evaluation every N episodes. 0 evaluates only before and after training.",
  testScenario: "Building on which to test the learned policy.",
  agentChecks: "Choose which agent architectures to include in the comparison.",
  exportLog: "Download the current run as JSON, including every percept, decision and metric.",
  exportCsv: "Download the comparison table as CSV for a spreadsheet.",
  compareAlgorithms: "Run every algorithm and every usable A* heuristic on the current endpoints.",
  evalUnseen: "Test the greedy local policy on eight random buildings never used in training.",
  train: "Train a Q-table using the settings above.",
  runCompare: "Run all selected agents on the same building and compare them.",
  runSearch: "Compute the route and the full step-by-step search trace.",
  run: "Run the simulation until it finishes or reaches the step limit.",
  step: "Advance the simulation by exactly one action.",
  reset: "Start over with the current settings.",
  buildNav: "Create the navigating agent using the current map, endpoints and hidden connections.",
  navStep: "Let the navigating agent sense and act once.",
  navRun: "Let the navigating agent continue until it arrives or finds no route.",
};

/** Attach the help text and a tooltip to every known input on the current page. */
export function applyHelpText() {
  for (const [id, help] of Object.entries(HELP_TEXT)) {
    const el = document.getElementById(id);
    if (!el || el.dataset.helpApplied) continue;
    el.dataset.helpApplied = "1";
    el.title = help;
    // Buttons and checkboxes get a tooltip only, so the control rows stay tidy.
    if (el.tagName === "BUTTON" || el.type === "checkbox") continue;
    const p = document.createElement("p");
    p.className = "help";
    p.textContent = help;
    el.insertAdjacentElement("afterend", p);
  }
}

/**
 * Check every visible numeric input against its min and max attributes.
 * Returns false and marks invalid fields when something is out of range.
 */
export function validateNumbers() {
  let valid = true;
  for (const input of document.querySelectorAll("input[type=number]")) {
    if (input.closest("[hidden]")) continue;
    const raw = input.value.trim();
    if (raw === "") {
      input.classList.remove("invalid");
      continue; // optional blank, for example an unlimited battery
    }
    const value = Number(raw);
    const min = input.min !== "" ? Number(input.min) : -Infinity;
    const max = input.max !== "" ? Number(input.max) : Infinity;
    const ok = Number.isFinite(value) && value >= min && value <= max;
    input.classList.toggle("invalid", !ok);
    if (!ok) valid = false;
  }
  return valid;
}

applyHelpText();
