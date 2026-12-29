// Compare Agents controller: run the selected architectures on one building.

import { VacuumScenario, preset, randomScenario } from "./core.js";
import { VacuumSimulation } from "./vacuum.js";
import { trainExactPolicy, trainLocalPolicy, TRAINING_CONFIG } from "./qlearning.js";
import { AGENT_KINDS, downloadText, escapeHtml, fmt, makeAgent, renderBars, validateNumbers } from "./ui.js";

const $ = (id) => document.getElementById(id);

let lastRows = [];

function fillAgentChecks() {
  $("agentChecks").innerHTML = AGENT_KINDS.map(
    ([kind, title]) =>
      `<label><input type="checkbox" class="agent-check" value="${kind}" checked> ${escapeHtml(title)}</label>`
  ).join("");
}

function selectedKinds() {
  return [...document.querySelectorAll(".agent-check:checked")].map((box) => box.value);
}

function randomFieldsVisible() {
  const random = $("scenario").value === "random";
  for (const id of ["randomRows", "randomCols", "randomSeed"]) $(id).hidden = !random;
}

function buildScenario() {
  const key = $("scenario").value;
  let base;
  if (key === "random") {
    base = randomScenario({
      rows: Number($("rows").value),
      cols: Number($("cols").value),
      obstacleDensity: 0.2,
      dirtDensity: 0.4,
      carpetDensity: 0.1,
      seed: Number($("seed").value),
    });
  } else {
    base = preset(key);
  }
  const battery = $("battery").value ? Number($("battery").value) : null;
  return new VacuumScenario({
    name: base.name,
    description: base.description,
    layout: base.layout,
    start: base.start,
    dirt: Object.fromEntries(base.dirt),
    sensor: $("sensor").value,
    dirtSpawnRate: base.dirtSpawnRate,
    seed: base.seed,
    battery,
  });
}

function quickPolicy(scenario) {
  const config = {
    ...TRAINING_CONFIG,
    episodes: 300,
    max_steps: 80,
    evaluate_every: 150,
    evaluation_episodes: 10,
  };
  const rooms = [...scenario.layout.reachableFrom(scenario.start)];
  return rooms.length <= 12 ? trainExactPolicy(scenario, config) : trainLocalPolicy(config);
}

function runComparison() {
  if (!validateNumbers()) {
    $("compareResult").innerHTML =
      '<p><span class="badge warn">Check the inputs</span> Each number must be within the range described in its help text.</p>';
    return;
  }
  const kinds = selectedKinds();
  if (!kinds.length) {
    $("compareResult").innerHTML = '<p><span class="badge warn">Nothing selected</span> Tick at least one agent.</p>';
    return;
  }
  const scenario = buildScenario();
  const maxSteps = Number($("maxSteps").value);
  const rows = [];
  let policy = null;
  $("compareProgress").hidden = false;
  $("compareNote").textContent = "Running. The learning agent trains a small policy first.";

  // Yield once so the browser can paint the progress state before the blocking work.
  setTimeout(() => {
    try {
      for (let i = 0; i < kinds.length; i++) {
        const kind = kinds[i];
        const title = AGENT_KINDS.find(([k]) => k === kind)[1];
        if (kind === "learning") policy = quickPolicy(scenario);
        const agent = makeAgent(kind, { scenario, policy, seed: 1 });
        const sim = new VacuumSimulation(scenario, agent, maxSteps).run();
        const m = sim.metrics();
        rows.push({
          kind,
          name: title,
          finish: sim.finishReason,
          steps: m.steps,
          energy: m.energy,
          bumps: m.bumps,
          coverage: m.coverage,
          complete: m.complete,
        });
        $("compareProgress").value = (i + 1) / kinds.length;
      }
      renderResults(rows, policy);
    } catch (error) {
      $("compareResult").innerHTML = `<p><span class="badge bad">Error</span> ${escapeHtml(error.message)}</p>`;
    } finally {
      $("compareProgress").hidden = true;
      $("compareNote").textContent = "";
    }
  }, 30);
}

function bestOf(rows, key) {
  const completed = rows.filter((r) => r.complete);
  const pool = completed.length ? completed : rows;
  if (!pool.length) return null;
  return pool.reduce((best, r) => (r[key] < best[key] ? r : best), pool[0]);
}

function renderResults(rows, policy) {
  lastRows = rows;
  const bestSteps = bestOf(rows, "steps");
  const bestEnergy = bestOf(rows, "energy");
  $("compareResult").innerHTML =
    `<table class="data"><tr><th>Agent</th><th>Finish reason</th><th class="num">Steps</th>` +
    `<th class="num">Energy</th><th class="num">Bumps</th><th class="num">Coverage</th><th>Complete</th></tr>` +
    rows
      .map((r) => {
        const tags = [];
        if (bestSteps && r === bestSteps) tags.push('<span class="badge good">fewest steps</span>');
        if (bestEnergy && r === bestEnergy) tags.push('<span class="badge info">least energy</span>');
        return `<tr${r === bestSteps || r === bestEnergy ? ' class="selected"' : ""}>` +
          `<td>${escapeHtml(r.name)} ${tags.join(" ")}</td><td>${escapeHtml(r.finish)}</td>` +
          `<td class="num">${r.steps}</td><td class="num">${fmt(r.energy)}</td>` +
          `<td class="num">${r.bumps}</td><td class="num">${fmt(r.coverage * 100)}%</td>` +
          `<td>${r.complete ? '<span class="badge good">Yes</span>' : '<span class="badge bad">No</span>'}</td></tr>`;
      })
      .join("") +
    `</table>` +
    (policy
      ? `<p class="small muted">Learning agent policy: ${policy.table.size} states, ${policy.table.updates} Q-updates, ` +
        `${policy.representation} representation.</p>`
      : "");
  renderBars(
    $("stepsBars"),
    rows.map((r) => ({ name: r.name, value: r.steps }))
  );
  renderBars(
    $("energyBars"),
    rows.map((r) => ({ name: r.name, value: r.energy })),
    { color: "energy" }
  );
}

$("runCompare").addEventListener("click", runComparison);
$("exportCsv").addEventListener("click", () => {
  if (!lastRows.length) {
    $("compareNote").textContent = "Run a comparison first, then export.";
    return;
  }
  const header = "agent,finish_reason,steps,energy,bumps,coverage,complete";
  const lines = lastRows.map((r) =>
    [r.name, `"${r.finish.replaceAll('"', '""')}"`, r.steps, r.energy, r.bumps, fmt(r.coverage * 100) + "%", r.complete]
      .join(",")
  );
  downloadText("aial-agent-comparison.csv", [header, ...lines].join("\n"), "text/csv");
});
$("scenario").addEventListener("change", randomFieldsVisible);

/** Apply a real-world example setup and start the comparison. */
function applyExample({ scenario, sensor, battery }) {
  if (scenario) {
    $("scenario").value = scenario;
    randomFieldsVisible();
  }
  if (sensor) $("sensor").value = sensor;
  if (battery !== undefined) $("battery").value = battery;
  for (const box of document.querySelectorAll(".agent-check")) box.checked = true;
  runComparison();
}

$("exApartment").addEventListener("click", () => applyExample({ scenario: "apartment", sensor: "adjacent", battery: "" }));
$("exBattery").addEventListener("click", () => applyExample({ scenario: "office", sensor: "local", battery: 80 }));

fillAgentChecks();
randomFieldsVisible();
