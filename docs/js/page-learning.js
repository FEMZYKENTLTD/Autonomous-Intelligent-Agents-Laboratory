// Q-Learning controller: train a policy, inspect evaluations, test it.

import { VacuumScenario, preset } from "./core.js";
import { VacuumSimulation } from "./vacuum.js";
import { trainExactPolicy, trainLocalPolicy, TRAINING_CONFIG } from "./qlearning.js";
import { escapeHtml, fmt, makeAgent, renderVacuumGrid } from "./ui.js";

const $ = (id) => document.getElementById(id);

const PRESET_KEYS = ["classic", "studio", "apartment", "office", "maze"];
const MAX_EXACT_ROOMS = 12;

let policy = null;
let trainingScenario = null;

function roomCount(key) {
  const scenario = preset(key);
  return [...scenario.layout.reachableFrom(scenario.start)].length;
}

function fillBuildings() {
  const exact = $("representation").value === "exact";
  $("building").innerHTML = PRESET_KEYS.map((key) => {
    const count = roomCount(key);
    const disabled = exact && count > MAX_EXACT_ROOMS;
    const label = `${preset(key).name} (${count} rooms)${disabled ? " - too many for exact states" : ""}`;
    return `<option value="${key}"${disabled ? " disabled" : ""}>${escapeHtml(label)}</option>`;
  }).join("");
  const firstEnabled = [...$("building").options].find((o) => !o.disabled);
  if (firstEnabled) $("building").value = firstEnabled.value;
  $("testScenario").innerHTML = PRESET_KEYS.map(
    (key) => `<option value="${key}">${escapeHtml(preset(key).name)}</option>`
  ).join("");
}

function toggleRepresentation() {
  const exact = $("representation").value === "exact";
  $("buildingField").hidden = !exact;
  $("sensorField").hidden = exact;
  fillBuildings();
}

function trainingConfig() {
  return {
    ...TRAINING_CONFIG,
    episodes: Number($("episodes").value),
    max_steps: Number($("maxSteps").value),
    dirt_probability: Number($("dirtProbability").value),
    seed: Number($("seed").value),
    evaluate_every: Number($("evaluateEvery").value),
    evaluation_episodes: 20,
  };
}

function trainNow() {
  const exact = $("representation").value === "exact";
  const config = trainingConfig();
  trainingScenario = exact ? preset($("building").value) : null;
  $("trainProgress").hidden = false;
  $("trainProgress").value = 0;
  $("policyResult").innerHTML = '<p class="muted">Training in progress...</p>';
  $("evalWrap").innerHTML = "";
  $("trainNote").textContent = "Training. Large runs can pause the page for a few seconds.";
  setTimeout(() => {
    try {
      const onProgress = (fraction) => {
        $("trainProgress").value = fraction;
      };
      policy = exact
        ? trainExactPolicy(trainingScenario, config, onProgress)
        : trainLocalPolicy(config, $("sensor").value, onProgress);
      renderPolicy();
      $("trainNote").textContent = "Training complete.";
    } catch (error) {
      $("policyResult").innerHTML = `<p><span class="badge bad">Error</span> ${escapeHtml(error.message)}</p>`;
      $("trainNote").textContent = "";
    } finally {
      $("trainProgress").hidden = true;
    }
  }, 30);
}

function tile(label, value) {
  return `<div class="tile"><div class="k">${escapeHtml(label)}</div><div class="v">${value}</div></div>`;
}

function renderPolicy() {
  const summary = policy.summary();
  const [before, after] = policy.beforeAfter();
  const row = (label, a, b, digits = 2, percent = false) => {
    const format = (v) => (v === null ? "-" : percent ? `${fmt(v * 100)}%` : fmt(v, digits));
    return `<tr><td>${escapeHtml(label)}</td><td class="num">${format(a)}</td><td class="num">${format(b)}</td></tr>`;
  };
  $("policyResult").innerHTML =
    `<div class="tiles">` +
    tile("Representation", escapeHtml(policy.representation)) +
    tile("States", summary.states) +
    tile("Q-values", summary.q_values) +
    tile("Q-updates", summary.q_updates) +
    tile("Seconds", fmt(summary.training_seconds)) +
    `</div>` +
    `<h3>Before and after learning</h3>` +
    `<table class="data"><tr><th>Metric</th><th class="num">Before</th><th class="num">After</th></tr>` +
    row("Completion rate", before.completion_rate, after.completion_rate, 2, true) +
    row("Mean reward", before.mean_reward, after.mean_reward) +
    row("Mean steps", before.mean_steps, after.mean_steps) +
    row("Mean energy", before.mean_energy, after.mean_energy) +
    row("Steps when completed", before.steps_when_completed, after.steps_when_completed) +
    `</table>`;

  const evaluations = policy.history.evaluations;
  $("evalWrap").innerHTML =
    `<table class="data"><tr><th>Episode</th><th class="num">Completion</th><th class="num">Mean reward</th>` +
    `<th class="num">Mean steps</th><th class="num">Mean energy</th></tr>` +
    evaluations
      .map(
        (e) =>
          `<tr><td class="num">${e.episode}</td><td class="num">${fmt(e.completion_rate * 100)}%</td>` +
          `<td class="num">${fmt(e.mean_reward)}</td><td class="num">${fmt(e.mean_steps)}</td>` +
          `<td class="num">${fmt(e.mean_energy)}</td></tr>`
      )
      .join("") +
    `</table>`;
  drawEvalChart(evaluations);
}

/** Completion-rate line chart on a canvas. */
function drawEvalChart(evaluations) {
  const canvas = $("evalCanvas");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 720;
  const height = 240;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!evaluations.length) return;
  const pad = 42;
  const x = (i) => pad + (i / Math.max(1, evaluations.length - 1)) * (width - 2 * pad);
  const y = (rate) => height - pad - rate * (height - 2 * pad);
  ctx.strokeStyle = "#d8e0e8";
  ctx.lineWidth = 1;
  for (const rate of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath();
    ctx.moveTo(pad, y(rate));
    ctx.lineTo(width - pad, y(rate));
    ctx.stroke();
    ctx.fillStyle = "#5b6b7b";
    ctx.font = "10px Arial";
    ctx.textAlign = "right";
    ctx.fillText(`${rate * 100}%`, pad - 6, y(rate) + 3);
  }
  ctx.beginPath();
  evaluations.forEach((e, i) => {
    const px = x(i);
    const py = y(e.completion_rate);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.fillStyle = "#5b6b7b";
  ctx.textAlign = "left";
  ctx.fillText(`episode 0`, pad, height - 12);
  ctx.textAlign = "right";
  ctx.fillText(`episode ${evaluations[evaluations.length - 1].episode}`, width - pad, height - 12);
}

function testScenario() {
  const exact = $("representation").value === "exact";
  if (exact && trainingScenario) return trainingScenario;
  const base = preset($("testScenario").value);
  return new VacuumScenario({
    name: base.name,
    description: base.description,
    layout: base.layout,
    start: base.start,
    dirt: Object.fromEntries(base.dirt),
    sensor: exact ? base.sensor : $("sensor").value,
    dirtSpawnRate: base.dirtSpawnRate,
    seed: base.seed,
    battery: base.battery,
  });
}

function runLearnedPolicy() {
  if (!policy) {
    $("testNote").textContent = "Train a policy first.";
    return;
  }
  const scenario = testScenario();
  const agent = makeAgent("learning", { scenario, policy, seed: 1 });
  const sim = new VacuumSimulation(scenario, agent, 500).run();
  const m = sim.metrics();
  renderVacuumGrid($("testGrid"), scenario, sim.env);
  $("testMetrics").innerHTML =
    tile("Steps", m.steps) +
    tile("Energy", fmt(m.energy)) +
    tile("Bumps", m.bumps) +
    tile("Coverage", `${fmt(m.coverage * 100)}%`) +
    tile("Complete", m.complete ? '<span class="badge good">Yes</span>' : '<span class="badge bad">No</span>');
  $("testFinish").innerHTML = `<span class="badge info">${escapeHtml(sim.finishReason)}</span>`;
  $("testNote").textContent = `Tested on ${scenario.name} with the ${policy.representation} policy.`;
}

$("representation").addEventListener("change", toggleRepresentation);
$("train").addEventListener("click", trainNow);
$("testRun").addEventListener("click", runLearnedPolicy);

toggleRepresentation();
