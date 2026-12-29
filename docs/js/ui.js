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
