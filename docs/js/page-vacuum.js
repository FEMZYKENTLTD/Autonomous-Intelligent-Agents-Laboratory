// Vacuum Lab controller: configuration, stepping, rendering.

import {
  Action, VacuumScenario, preset, randomScenario, describePercept,
} from "./core.js";
import { VacuumSimulation } from "./vacuum.js";
import { trainExactPolicy, trainLocalPolicy, TRAINING_CONFIG } from "./qlearning.js";
import {
  AGENT_KINDS, downloadText, escapeHtml, fmt, makeAgent, renderBeliefGrid, renderVacuumGrid,
} from "./ui.js";

const $ = (id) => document.getElementById(id);

const scenarioSelect = $("scenario");
const sensorSelect = $("sensor");
const agentSelect = $("agent");
const weightsSelect = $("weights");
const maxStepsInput = $("maxSteps");

let sim = null;
let currentScenario = null;

function randomFieldsVisible() {
  const random = scenarioSelect.value === "random";
  for (const id of ["randomRows", "randomCols", "randomSeed"]) $(id).hidden = !random;
}

function buildScenario() {
  const key = scenarioSelect.value;
  const sensor = sensorSelect.value;
  let scenario;
  if (key === "random") {
    scenario = randomScenario({
      rows: Number($("rows").value),
      cols: Number($("cols").value),
      obstacleDensity: 0.2,
      dirtDensity: 0.4,
      carpetDensity: 0.1,
      seed: Number($("seed").value),
      sensor,
    });
  } else {
    const base = preset(key);
    scenario = new VacuumScenario({
      name: base.name,
      description: base.description,
      layout: base.layout,
      start: base.start,
      dirt: Object.fromEntries(base.dirt),
      sensor,
      dirtSpawnRate: base.dirtSpawnRate,
      seed: base.seed,
      battery: base.battery,
    });
  }
  // Advanced run settings: a battery limit and dirt that re-appears over time.
  const battery = $("battery").value ? Number($("battery").value) : null;
  return new VacuumScenario({
    name: scenario.name,
    description: scenario.description,
    layout: scenario.layout,
    start: scenario.start,
    dirt: Object.fromEntries(scenario.dirt),
    sensor: scenario.sensor,
    dirtSpawnRate: Number($("spawnRate").value),
    seed: scenario.seed,
    battery,
  });
}

/** A small policy so the learning agent can run in the lab without a wait. */
function quickPolicy(scenario) {
  const config = {
    ...TRAINING_CONFIG,
    episodes: 300,
    max_steps: 80,
    evaluate_every: 150,
    evaluation_episodes: 10,
  };
  const rooms = [...scenario.layout.reachableFrom(scenario.start)];
  if (rooms.length <= 12) return trainExactPolicy(scenario, config);
  return trainLocalPolicy(config);
}

function resetRun() {
  currentScenario = buildScenario();
  const kind = agentSelect.value;
  let policy = null;
  const notes = [];
  if (kind === "learning") {
    notes.push("Training a small Q-learning policy for this building (300 episodes) before the run.");
    policy = quickPolicy(currentScenario);
    notes.push(`Policy: ${policy.table.size} states, ${policy.table.updates} Q-updates.`);
  }
  if (kind === "utility_based") notes.push(`Utility profile: ${weightsSelect.value}.`);
  if (currentScenario.battery != null) notes.push(`Battery limit: ${currentScenario.battery} energy units.`);
  if (currentScenario.dirtSpawnRate > 0) notes.push(`Dirt re-appearance rate: ${currentScenario.dirtSpawnRate}.`);
  notes.push(`Sensor mode: ${sensorSelect.value}. Agent: ${AGENT_KINDS.find(([k]) => k === kind)[1]}.`);
  $("configNote").textContent = notes.join(" ");
  const agent = makeAgent(kind, {
    scenario: currentScenario,
    policy,
    seed: 1,
    weights: weightsSelect.value,
  });
  sim = new VacuumSimulation(currentScenario, agent, Number(maxStepsInput.value));
  $("runTitle").textContent = `${currentScenario.name} - ${sim.agent.name}`;
  render();
  renderBelief();
}

function tile(label, value) {
  return `<div class="tile"><div class="k">${escapeHtml(label)}</div><div class="v">${value}</div></div>`;
}

function render() {
  if (!sim) return;
  renderVacuumGrid($("grid"), currentScenario, sim.env);
  const m = sim.metrics();
  const complete = m.complete
    ? '<span class="badge good">Yes</span>'
    : '<span class="badge bad">No</span>';
  $("metrics").innerHTML = [
    tile("Steps", m.steps),
    tile("Energy", fmt(m.energy)),
    tile("Bumps", m.bumps),
    tile("Coverage", `${fmt(m.coverage * 100)}%`),
    tile("Remaining dirt", m.remaining_dirty_rooms),
    tile("Complete", complete),
  ].join("");

  const last = sim.lastRecord;
  if (last) {
    $("percept").textContent = describePercept(last.percept, (cell) => currentScenario.layout.label(cell));
    const d = last.decision;
    const candidates = d.candidates && d.candidates.length
      ? `<table class="data"><tr><th>Option</th><th class="num">Score</th><th></th></tr>${d.candidates
          .map(
            (c) =>
              `<tr${c.selected ? ' class="selected"' : ""}><td>${escapeHtml(c.label)}</td>` +
              `<td class="num">${fmt(c.score, 2)}</td><td>${c.selected ? "chosen" : ""}</td></tr>`
          )
          .join("")}</table>`
      : "";
    $("decision").innerHTML =
      `<p><span class="badge info">${escapeHtml(d.action)}</span> ` +
      `<strong>${escapeHtml(d.rule)}</strong></p>` +
      `<p>${escapeHtml(d.reason)}</p>` +
      (d.plan && d.plan.length
        ? `<p>Plan: ${d.plan.map((p) => escapeHtml(currentScenario.layout.label(p))).join(" -&gt; ")}</p>`
        : "") +
      candidates;
  } else {
    $("percept").textContent = "Press Step or Run to begin.";
    $("decision").innerHTML = "";
  }

  renderBelief();

  const finish = sim.finishReason
    ? `<p><span class="badge ${sim.finishReason.includes("stopped") ? "warn" : "info"}">${escapeHtml(sim.finishReason)}</span></p>`
    : "";
  $("logWrap").innerHTML =
    finish +
    (sim.records.length
      ? `<table class="data"><tr><th>#</th><th>Room</th><th>Action</th><th>Rule</th><th>Outcome</th><th class="num">Energy</th><th class="num">Dirt left</th></tr>${sim.records
          .map((r) => {
            const room = currentScenario.layout.label(r.result.position_before);
            return `<tr><td class="num">${r.index}</td><td>${escapeHtml(room)}</td>` +
              `<td>${escapeHtml(r.decision.action)}</td><td>${escapeHtml(r.decision.rule)}</td>` +
              `<td>${escapeHtml(r.result.message)}</td><td class="num">${fmt(r.energy)}</td>` +
              `<td class="num">${r.remaining_dirty}</td></tr>`;
          })
          .join("")}</table>`
      : '<p class="muted">No actions yet.</p>');
}

function renderBelief() {
  const show = $("showBelief").checked;
  $("beliefCard").hidden = !show;
  if (!show || !sim) return;
  const model = sim.agent.model;
  if (!model) {
    $("beliefGrid").innerHTML = "";
    $("beliefNote").textContent =
      "The simple reflex agent keeps no map: it only reacts to the current percept.";
    return;
  }
  renderBeliefGrid($("beliefGrid"), currentScenario, model, sim.env.position);
  const explored = [...model.cells.values()].filter((c) => c.explored).length;
  $("beliefNote").textContent =
    `${model.cells.size} rooms discovered so far; ${explored} fully explored. ` +
    "Unknown dirt is shown as '?', because the agent has not confirmed it.";
}

$("exportLog").addEventListener("click", () => {
  if (!sim) return;
  const payload = {
    scenario: currentScenario.name,
    agent: sim.agent.name,
    sensor: currentScenario.sensor,
    battery: currentScenario.battery,
    dirt_spawn_rate: currentScenario.dirtSpawnRate,
    finish_reason: sim.finishReason,
    metrics: sim.metrics(),
    actions: sim.actionLog(),
  };
  downloadText(`aial-${agentSelect.value}-log.json`, JSON.stringify(payload, null, 2), "application/json");
});

$("showBelief").addEventListener("change", renderBelief);

scenarioSelect.addEventListener("change", () => {
  randomFieldsVisible();
  resetRun();
});
sensorSelect.addEventListener("change", resetRun);
agentSelect.addEventListener("change", () => {
  $("weightsField").hidden = agentSelect.value !== "utility_based";
  resetRun();
});
weightsSelect.addEventListener("change", resetRun);
for (const id of ["rows", "cols", "seed", "maxSteps", "battery", "spawnRate"]) {
  $(id).addEventListener("change", resetRun);
}

$("reset").addEventListener("click", resetRun);
$("step").addEventListener("click", () => {
  if (!sim || sim.finished) resetRun();
  if (!sim.finished) sim.step();
  render();
});
$("run").addEventListener("click", () => {
  if (!sim || sim.finished) resetRun();
  if (!sim.finished) sim.run();
  render();
});

randomFieldsVisible();
$("weightsField").hidden = agentSelect.value !== "utility_based";
resetRun();
