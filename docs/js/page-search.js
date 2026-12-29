// Search Lab controller: algorithm runs, traces and the navigating agent.

import {
  MAPS, DEFAULT_ENDPOINTS, ALGORITHMS, ALGORITHM_TITLES, HEURISTIC_TITLES,
  runSearch, makeHeuristic, defaultHeuristic, DestinationSearchAgent,
} from "./search.js";
import { drawGraph, escapeHtml, fmt, renderBars } from "./ui.js";

const $ = (id) => document.getElementById(id);

const mapSelect = $("map");
const algorithmSelect = $("algorithm");
const heuristicSelect = $("heuristic");
const startSelect = $("start");
const goalSelect = $("goal");

let navAgent = null;

function fillSelect(select, values, selected) {
  select.innerHTML = values
    .map((v) => `<option value="${escapeHtml(v)}"${v === selected ? " selected" : ""}>${escapeHtml(v)}</option>`)
    .join("");
}

function setupHeuristics() {
  const graph = MAPS[mapSelect.value]();
  const goal = goalSelect.value;
  let recommended = "euclidean";
  try {
    recommended = defaultHeuristic(graph, goal);
  } catch {
    recommended = "euclidean";
  }
  fillSelect(heuristicSelect, Object.keys(HEURISTIC_TITLES), recommended);
  $("heuristic").title = "";
}

function setupEndpoints() {
  const key = mapSelect.value;
  const graph = MAPS[key]();
  const [start, goal] = DEFAULT_ENDPOINTS[key];
  fillSelect(startSelect, graph.nodes, start);
  fillSelect(goalSelect, graph.nodes, goal);
  setupHeuristics();
}

function currentHeuristicName() {
  return heuristicSelect.value;
}

function runSearchNow() {
  const graph = MAPS[mapSelect.value]();
  const start = startSelect.value;
  const goal = goalSelect.value;
  const algorithm = algorithmSelect.value;
  let heuristic = null;
  try {
    if (algorithm === "astar") heuristic = makeHeuristic(currentHeuristicName(), graph, goal);
    var result = runSearch(algorithm, graph, start, goal, heuristic);
  } catch (error) {
    $("searchResult").innerHTML = `<p><span class="badge bad">Error</span> ${escapeHtml(error.message)}</p>`;
    $("traceWrap").innerHTML = "";
    return;
  }
  const found = result.found
    ? '<span class="badge good">Route found</span>'
    : '<span class="badge bad">No route</span>';
  $("searchResult").innerHTML =
    `<p>${found} <strong>${escapeHtml(ALGORITHM_TITLES[algorithm])}</strong> from ${escapeHtml(start)} to ${escapeHtml(goal)}.</p>` +
    `<p>${escapeHtml(result.message)}</p>` +
    `<div class="tiles">` +
    `<div class="tile"><div class="k">Cost</div><div class="v">${fmt(result.cost)}</div></div>` +
    `<div class="tile"><div class="k">Moves</div><div class="v">${result.path.length - 1}</div></div>` +
    `<div class="tile"><div class="k">Expanded</div><div class="v">${result.expanded.length}</div></div>` +
    `<div class="tile"><div class="k">Generated</div><div class="v">${result.generated}</div></div>` +
    `<div class="tile"><div class="k">Iterations</div><div class="v">${result.iterations}</div></div>` +
    `</div>` +
    (result.path.length ? `<p>Route: ${result.path.map(escapeHtml).join(" -&gt; ")}</p>` : "");

  drawGraph($("graphCanvas"), graph, {
    path: result.path,
    explored: result.expanded,
    start,
    goal,
    showCosts: true,
  });

  const rows = result.trace.slice(0, 80).map((t) => {
    const frontier = t.frontier.slice(0, 8).map(([n, f]) => `${escapeHtml(n)} (${fmt(f)})`).join(", ");
    return `<tr><td class="num">${t.number}</td><td>${escapeHtml(t.node)}</td>` +
      `<td class="num">${fmt(t.g)}</td><td class="num">${fmt(t.h)}</td>` +
      `<td>${t.added.length ? t.added.map(escapeHtml).join(", ") : "-"}</td>` +
      `<td>${frontier || "-"}</td><td>${escapeHtml(t.note)}</td></tr>`;
  });
  $("traceWrap").innerHTML =
    `<table class="data"><tr><th>#</th><th>Node</th><th class="num">g</th><th class="num">h</th>` +
    `<th>Added</th><th>Frontier (f)</th><th>Note</th></tr>${rows.join("")}</table>` +
    (result.trace.length > 80 ? `<p class="small muted">Showing the first 80 of ${result.trace.length} trace rows.</p>` : "");
  $("searchNote").textContent =
    algorithm === "astar"
      ? `Heuristic: ${HEURISTIC_TITLES[currentHeuristicName()]}.`
      : "This algorithm does not use a heuristic.";
}

function buildEdgeList() {
  const graph = MAPS[mapSelect.value]();
  $("edgeList").innerHTML = graph
    .edges()
    .map(
      ([u, v, cost], i) =>
        `<label style="display:block;margin:2px 0"><input type="checkbox" class="hidden-edge" data-i="${i}"> ` +
        `Hide ${escapeHtml(u)} - ${escapeHtml(v)} (cost ${fmt(cost)})</label>`
    )
    .join("");
}

function hiddenBlocks() {
  const graph = MAPS[mapSelect.value]();
  return [...document.querySelectorAll(".hidden-edge:checked")].map((box) => {
    const [u, v] = graph.edges()[Number(box.dataset.i)];
    return [u, v];
  });
}

function buildNavAgent() {
  const graph = MAPS[mapSelect.value]();
  const algorithm = algorithmSelect.value;
  const heuristic = currentHeuristicName();
  try {
    navAgent = new DestinationSearchAgent(
      graph,
      startSelect.value,
      goalSelect.value,
      algorithm,
      heuristic,
      hiddenBlocks()
    );
  } catch (error) {
    $("navResult").innerHTML = `<p><span class="badge bad">Error</span> ${escapeHtml(error.message)}</p>`;
    navAgent = null;
    return;
  }
  renderNav();
}

function renderNav() {
  if (!navAgent) return;
  const graph = MAPS[mapSelect.value]();
  const blocks = hiddenBlocks();
  const last = navAgent.steps[navAgent.steps.length - 1] || null;
  const searches = navAgent.searches
    .map(
      (s, i) =>
        `<tr><td class="num">${i + 1}</td><td>${escapeHtml(ALGORITHM_TITLES[s.algorithm])}</td>` +
        `<td>${s.found ? "yes" : "no"}</td><td>${s.path.map(escapeHtml).join(" -&gt; ") || "-"}</td>` +
        `<td class="num">${fmt(s.cost)}</td><td class="num">${s.expanded.length}</td></tr>`
    )
    .join("");
  $("navResult").innerHTML =
    `<p>Status: <strong>${navAgent.status ?? "navigating"}</strong>; at ${escapeHtml(navAgent.location)}; ` +
    `route ${navAgent.route.map(escapeHtml).join(" -&gt; ")}; cost ${fmt(navAgent.cost)} ${escapeHtml(graph.units)}.</p>` +
    (last
      ? `<h3>Latest step ${last.index}</h3><p><strong>${escapeHtml(last.selected)}</strong> - ${escapeHtml(last.reason)}</p>` +
        `<p class="small">${escapeHtml(last.observation)}</p><p class="small">${escapeHtml(last.outcome)}</p>`
      : "") +
    (searches
      ? `<h3>Replanning searches</h3><table class="data"><tr><th>#</th><th>Algorithm</th><th>Found</th><th>Plan</th><th class="num">Cost</th><th class="num">Expanded</th></tr>${searches}</table>`
      : "");
  drawGraph($("navCanvas"), graph, {
    path: navAgent.route,
    start: navAgent.start,
    goal: navAgent.goal,
    current: navAgent.location,
    hiddenEdges: blocks,
    showCosts: true,
  });
}

/** Run every algorithm and every usable A* heuristic on the current endpoints. */
function compareAlgorithms() {
  const graph = MAPS[mapSelect.value]();
  const start = startSelect.value;
  const goal = goalSelect.value;
  const rows = [];
  const add = (label, algorithm, heuristicName) => {
    try {
      const heuristic = algorithm === "astar" ? makeHeuristic(heuristicName, graph, goal) : null;
      const result = runSearch(algorithm, graph, start, goal, heuristic);
      rows.push({
        label,
        found: result.found,
        cost: result.cost,
        moves: result.path.length - 1,
        expanded: result.expanded.length,
        generated: result.generated,
      });
    } catch {
      rows.push({ label, found: null, cost: null, moves: null, expanded: null, generated: null, skipped: true });
    }
  };
  for (const algorithm of ALGORITHMS) {
    add(
      algorithm === "astar" ? `A* (${currentHeuristicName()})` : ALGORITHM_TITLES[algorithm],
      algorithm,
      currentHeuristicName()
    );
  }
  for (const name of Object.keys(HEURISTIC_TITLES)) {
    if (name !== currentHeuristicName()) add(`A* (${name})`, "astar", name);
  }
  $("comparisonResult").innerHTML =
    `<table class="data"><tr><th>Method</th><th>Route</th><th class="num">Cost</th>` +
    `<th class="num">Moves</th><th class="num">Expanded</th><th class="num">Generated</th></tr>` +
    rows
      .map((r) =>
        r.skipped
          ? `<tr><td>${escapeHtml(r.label)}</td><td colspan="5" class="muted">not applicable to this map</td></tr>`
          : `<tr><td>${escapeHtml(r.label)}</td>` +
            `<td>${r.found ? '<span class="badge good">found</span>' : '<span class="badge bad">no route</span>'}</td>` +
            `<td class="num">${fmt(r.cost)}</td><td class="num">${r.moves}</td>` +
            `<td class="num">${r.expanded}</td><td class="num">${r.generated}</td></tr>`
      )
      .join("") +
    `</table>`;
  renderBars(
    $("comparisonBars"),
    rows.filter((r) => !r.skipped).map((r) => ({ name: r.label, value: r.expanded }))
  );
}

$("compareAlgorithms").addEventListener("click", compareAlgorithms);

mapSelect.addEventListener("change", () => {
  setupEndpoints();
  buildEdgeList();
  navAgent = null;
  $("navResult").innerHTML = "<p class=\"muted\">Build the agent to begin navigating.</p>";
  $("searchResult").innerHTML = '<p class="muted">Press Run search to compute a route.</p>';
  $("traceWrap").innerHTML = "";
});
algorithmSelect.addEventListener("change", () => {
  $("searchNote").textContent = "";
});
goalSelect.addEventListener("change", setupHeuristics);
$("runSearch").addEventListener("click", runSearchNow);
$("buildNav").addEventListener("click", buildNavAgent);
$("navStep").addEventListener("click", () => {
  if (!navAgent || navAgent.finished) buildNavAgent();
  if (navAgent && !navAgent.finished) navAgent.step();
  renderNav();
});
$("navRun").addEventListener("click", () => {
  if (!navAgent || navAgent.finished) buildNavAgent();
  if (navAgent) navAgent.run();
  renderNav();
});

setupEndpoints();
buildEdgeList();
runSearchNow();
