// Q-Learning controller: train a policy, inspect it, test transfer and reuse.

import { VacuumScenario, preset, randomScenario } from "./core.js";
import { VacuumSimulation } from "./vacuum.js";
import {
  LocalFeatureEncoder, REWARD_MODEL, VACUUM_ACTIONS, TRAINING_CONFIG,
  evaluate, trainExactPolicy, trainLocalPolicy,
} from "./qlearning.js";
import { escapeHtml, fmt, makeAgent, renderVacuumGrid, validateNumbers } from "./ui.js";

const $ = (id) => document.getElementById(id);

const PRESET_KEYS = ["classic", "studio", "apartment", "office", "maze"];
const MAX_EXACT_ROOMS = 12;

const REWARD_TEXT = {
  clean_dirt: "each dirt unit removed by SUCK",
  wasted_suck: "SUCK in an already clean room",
  move_per_energy: "each energy unit of a successful move",
  bump: "bumping into a wall or obstacle",
  new_clean_room: "each newly confirmed clean room",
  completion: "no reachable room needs attention any more",
};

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
  $("unseenResult").innerHTML = exact
    ? '<p class="muted">Exact states do not transfer to other buildings. Switch to local features to test generalization.</p>'
    : '<p class="muted">Train a local policy first.</p>';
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

function clearCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function trainNow() {
  if (!validateNumbers()) {
    $("trainNote").textContent =
      "Please correct the highlighted inputs: each number must be within the range described in its help text.";
    return;
  }
  const exact = $("representation").value === "exact";
  const config = trainingConfig();
  trainingScenario = exact ? preset($("building").value) : null;
  $("trainProgress").hidden = false;
  $("trainProgress").value = 0;
  $("policyResult").innerHTML = '<p class="muted">Training in progress...</p>';
  $("evalWrap").innerHTML = "";
  $("qTableWrap").innerHTML = '<p class="muted">Training in progress...</p>';
  clearCanvas($("evalCanvas"));
  clearCanvas($("rewardCanvas"));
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

function renderRewardModel() {
  $("rewardModel").innerHTML =
    `<table class="data"><tr><th>Event</th><th class="num">Reward</th><th>Meaning</th></tr>` +
    Object.entries(REWARD_MODEL)
      .map(
        ([key, value]) =>
          `<tr><td><code>${escapeHtml(key)}</code></td><td class="num">${value > 0 ? "+" : ""}${value}</td>` +
          `<td>${escapeHtml(REWARD_TEXT[key] ?? "")}</td></tr>`
      )
      .join("") +
    `</table>`;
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
  drawLineChart($("evalCanvas"), evaluations, (e) => e.completion_rate, {
    domain: [0, 1],
    format: (v) => `${Math.round(v * 100)}%`,
  });
  drawLineChart($("rewardCanvas"), evaluations, (e) => e.mean_reward, { format: (v) => fmt(v) });
  renderQTable();
}

/** Line chart of an evaluation metric on a canvas. */
function drawLineChart(canvas, evaluations, valueFn, { domain = null, format = (v) => fmt(v) } = {}) {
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
  const values = evaluations.map(valueFn);
  let [min, max] = domain ?? [Math.min(...values), Math.max(...values)];
  if (min === max) {
    min -= 1;
    max += 1;
  } else if (!domain) {
    const pad = (max - min) * 0.1;
    min -= pad;
    max += pad;
  }
  const pad = 46;
  const x = (i) => pad + (i / Math.max(1, evaluations.length - 1)) * (width - 2 * pad);
  const y = (v) => height - pad - ((v - min) / (max - min)) * (height - 2 * pad);
  ctx.font = "10px Arial";
  for (let i = 0; i <= 4; i++) {
    const v = min + ((max - min) * i) / 4;
    ctx.strokeStyle = "#d8e0e8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, y(v));
    ctx.lineTo(width - pad, y(v));
    ctx.stroke();
    ctx.fillStyle = "#5b6b7b";
    ctx.textAlign = "right";
    ctx.fillText(format(v), pad - 6, y(v) + 3);
  }
  ctx.beginPath();
  evaluations.forEach((e, i) => {
    const px = x(i);
    const py = y(valueFn(e));
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.fillStyle = "#5b6b7b";
  ctx.textAlign = "left";
  ctx.fillText(`episode ${evaluations[0].episode}`, pad, height - 12);
  ctx.textAlign = "right";
  ctx.fillText(`episode ${evaluations[evaluations.length - 1].episode}`, width - pad, height - 12);
}

/** The most-visited states with their learned Q-values. */
function renderQTable() {
  if (!policy) return;
  const encoder = policy.representation === "exact"
    ? policy.encoderFor(policy.trainingScenario)
    : new LocalFeatureEncoder();
  const states = [...policy.table._values.keys()]
    .sort((a, b) => (policy.table.visits.get(b) ?? 0) - (policy.table.visits.get(a) ?? 0))
    .slice(0, 15);
  const head =
    `<tr><th>State</th><th class="num">Visits</th>` +
    VACUUM_ACTIONS.map((a) => `<th class="num">${escapeHtml(a)}</th>`).join("") +
    `</tr>`;
  const rows = states.map((state) => {
    const values = policy.table.values(state, VACUUM_ACTIONS);
    return (
      `<tr><td>${escapeHtml(encoder.describe(state))}</td>` +
      `<td class="num">${policy.table.visits.get(state) ?? 0}</td>` +
      values.map((v) => `<td class="num">${fmt(v, 2)}</td>`).join("") +
      `</tr>`
    );
  });
  $("qTableWrap").innerHTML =
    `<table class="data">${head}${rows.join("")}</table>` +
    `<p class="small muted">Showing the ${states.length} most-visited of ${policy.table.size} states in the table.</p>`;
}

/** Greedy evaluation of a local policy on buildings never used in training. */
function evaluateUnseen() {
  const box = $("unseenResult");
  if (!policy) {
    box.innerHTML = '<p class="muted">Train a policy first.</p>';
    return;
  }
  if (policy.representation !== "local") {
    box.innerHTML =
      '<p><span class="badge warn">Not applicable</span> Exact states only apply to the training building. ' +
      "Switch to local features to test transfer to new buildings.</p>";
    return;
  }
  const scenarios = Array.from({ length: 8 }, (_, i) =>
    randomScenario({
      rows: 4,
      cols: 4,
      obstacleDensity: 0.2,
      dirtDensity: 0.5,
      carpetDensity: 0.1,
      seed: 5000 + i,
      sensor: $("sensor").value,
    })
  );
  const result = evaluate(policy.table, scenarios, () => new LocalFeatureEncoder(), {
    maxSteps: Number($("maxSteps").value),
    seed: 999,
  });
  box.innerHTML =
    `<div class="tiles">` +
    tile("Buildings", scenarios.length) +
    tile("Completion", `${fmt(result.completion_rate * 100)}%`) +
    tile("Mean reward", fmt(result.mean_reward)) +
    tile("Mean steps", fmt(result.mean_steps)) +
    tile("Mean energy", fmt(result.mean_energy)) +
    `</div>` +
    `<p class="small muted">Greedy policy (no exploration) on eight unseen random 4x4 buildings.</p>`;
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

/** Apply a real-world example setup and start training. */
function applyExample({ representation, building, episodes }) {
  $("representation").value = representation;
  toggleRepresentation();
  if (building) $("building").value = building;
  if (episodes !== undefined) $("episodes").value = episodes;
  trainNow();
}

$("exTransfer").addEventListener("click", () => applyExample({ representation: "local", episodes: 500 }));
$("exExact").addEventListener("click", () => applyExample({ representation: "exact", building: "studio", episodes: 500 }));

$("representation").addEventListener("change", toggleRepresentation);
$("train").addEventListener("click", trainNow);
$("testRun").addEventListener("click", runLearnedPolicy);
$("evalUnseen").addEventListener("click", evaluateUnseen);

renderRewardModel();
toggleRepresentation();
