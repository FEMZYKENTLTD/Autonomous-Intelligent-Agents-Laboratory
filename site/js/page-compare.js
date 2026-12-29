// Compare Agents controller: run all five architectures on one building.

import { VacuumScenario, preset } from "./core.js";
import { VacuumSimulation } from "./vacuum.js";
import { trainExactPolicy, trainLocalPolicy, TRAINING_CONFIG } from "./qlearning.js";
import { AGENT_KINDS, escapeHtml, fmt, makeAgent, renderBars } from "./ui.js";

const $ = (id) => document.getElementById(id);

function buildScenario() {
  const base = preset($("scenario").value);
  return new VacuumScenario({
    name: base.name,
    description: base.description,
    layout: base.layout,
    start: base.start,
    dirt: Object.fromEntries(base.dirt),
    sensor: $("sensor").value,
    dirtSpawnRate: base.dirtSpawnRate,
    seed: base.seed,
    battery: base.battery,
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
  const scenario = buildScenario();
  const maxSteps = Number($("maxSteps").value);
  const rows = [];
  let policy = null;
  $("compareProgress").hidden = false;
  $("compareNote").textContent = "Running. The learning agent trains a small policy first.";

  // Yield once so the browser can paint the progress state before the blocking work.
  setTimeout(() => {
    try {
      for (let i = 0; i < AGENT_KINDS.length; i++) {
        const [kind, title] = AGENT_KINDS[i];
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
        $("compareProgress").value = (i + 1) / AGENT_KINDS.length;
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

function renderResults(rows, policy) {
  $("compareResult").innerHTML =
    `<table class="data"><tr><th>Agent</th><th>Finish reason</th><th class="num">Steps</th>` +
    `<th class="num">Energy</th><th class="num">Bumps</th><th class="num">Coverage</th><th>Complete</th></tr>` +
    rows
      .map(
        (r) =>
          `<tr><td>${escapeHtml(r.name)}</td><td>${escapeHtml(r.finish)}</td>` +
          `<td class="num">${r.steps}</td><td class="num">${fmt(r.energy)}</td>` +
          `<td class="num">${r.bumps}</td><td class="num">${fmt(r.coverage * 100)}%</td>` +
          `<td>${r.complete ? '<span class="badge good">Yes</span>' : '<span class="badge bad">No</span>'}</td></tr>`
      )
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
