// Search Lab controller: algorithm runs, traces and the navigating agent.

import {
  MAPS, DEFAULT_ENDPOINTS, ALGORITHMS, ALGORITHM_TITLES, HEURISTIC_TITLES, LocationGraph,
  runSearch, makeHeuristic, defaultHeuristic, DestinationSearchAgent,
} from "./search.js";
import { downloadText, drawGraph, escapeHtml, fmt, renderBars, validateNumbers } from "./ui.js";
import { ENVIRONMENT_TITLES, addPickedLocation, generateEnvironmentMap } from "./environment-map.js";
import { setupGooglePicker } from "./location-picker.js";

const $ = (id) => document.getElementById(id);

const mapSelect = $("map");
const algorithmSelect = $("algorithm");
const heuristicSelect = $("heuristic");
const startSelect = $("start");
const goalSelect = $("goal");
const environmentSelect = $("environment");
const locationCountInput = $("locationCount");
const mapSeedInput = $("mapSeed");

let navAgent = null;
let customGraph = null; // imported or automatically generated map, when present
let customNodeOrder = []; // node order from the imported file

/** The graph currently selected, including an imported map. */
function graphForCurrent() {
  if (mapSelect.value === "custom" && customGraph) return customGraph;
  return MAPS[mapSelect.value]();
}

function fillSelect(select, values, selected) {
  select.innerHTML = values
    .map((v) => `<option value="${escapeHtml(v)}"${v === selected ? " selected" : ""}>${escapeHtml(v)}</option>`)
    .join("");
}

function setupHeuristics() {
  const graph = graphForCurrent();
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
  const graph = graphForCurrent();
  let start;
  let goal;
  if (key === "custom") {
    // Use the node order from the imported file, not alphabetical order.
    const nodes = customNodeOrder.length ? customNodeOrder : graph.nodes;
    [start, goal] = [nodes[0], nodes[nodes.length - 1]];
  } else {
    [start, goal] = DEFAULT_ENDPOINTS[key];
  }
  fillSelect(startSelect, graph.nodes, start);
  fillSelect(goalSelect, graph.nodes, goal);
  setupHeuristics();
}

function currentHeuristicName() {
  return heuristicSelect.value;
}

function runSearchNow() {
  if (!validateNumbers()) {
    $("searchResult").innerHTML =
      '<p><span class="badge warn">Check the inputs</span> Each number must be within the range described in its help text.</p>';
    return;
  }
  const graph = graphForCurrent();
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
  const graph = graphForCurrent();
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
  const graph = graphForCurrent();
  return [...document.querySelectorAll(".hidden-edge:checked")].map((box) => {
    const [u, v] = graph.edges()[Number(box.dataset.i)];
    return [u, v];
  });
}

function buildNavAgent() {
  const graph = graphForCurrent();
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
  const graph = graphForCurrent();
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
  if (!validateNumbers()) {
    $("comparisonResult").innerHTML =
      '<p><span class="badge warn">Check the inputs</span> Correct the highlighted numbers before comparing.</p>';
    return;
  }
  const graph = graphForCurrent();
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

/** Build and validate a location graph from an imported map JSON object. */
function graphFromMapData(data) {
  if (!data || typeof data !== "object") throw new Error("the file must contain a JSON object");
  const graph = new LocationGraph(data.name ?? "Imported map", Boolean(data.directed), data.units ?? "units");
  if (!Array.isArray(data.nodes) || data.nodes.length < 2) {
    throw new Error("nodes must be a list with at least two locations");
  }
  for (const node of data.nodes) {
    if (!node || typeof node.name !== "string" || !Number.isFinite(node.x) || !Number.isFinite(node.y)) {
      throw new Error("each node needs a name and numeric x and y coordinates");
    }
    graph.addNode(node.name, node.x, node.y);
  }
  if (!Array.isArray(data.edges) || data.edges.length === 0) {
    throw new Error("edges must be a non-empty list of [from, to, cost] triples");
  }
  for (const edge of data.edges) {
    if (!Array.isArray(edge) || edge.length < 2) throw new Error("each edge must be [from, to, cost]");
    graph.addEdge(edge[0], edge[1], edge.length > 2 ? Number(edge[2]) : null);
  }
  return graph;
}

const EXAMPLE_MAP = {
  name: "Example delivery map",
  directed: false,
  units: "km",
  nodes: [
    { name: "Depot", x: 0, y: 0 },
    { name: "Shop", x: 2, y: 1 },
    { name: "Office", x: 4, y: 0 },
    { name: "Warehouse", x: 3, y: 3 },
    { name: "Clinic", x: 1, y: 3 },
  ],
  edges: [
    ["Depot", "Shop", 2.5],
    ["Shop", "Office", 2],
    ["Depot", "Clinic", 3],
    ["Clinic", "Warehouse", 2],
    ["Warehouse", "Office", 1.5],
    ["Shop", "Warehouse", 2.8],
  ],
};

function ensureCustomOption(label = "Imported map") {
  let option = mapSelect.querySelector('option[value="custom"]');
  if (!option) {
    option = document.createElement("option");
    option.value = "custom";
    mapSelect.appendChild(option);
  }
  option.textContent = label;
}

/** Make a generated or imported graph the active, editable search map. */
function activateCustomGraph(graph, label, order = null) {
  customGraph = graph;
  customNodeOrder = order ?? graph.locationOrder ?? graph.nodes;
  ensureCustomOption(label);
  mapSelect.value = "custom";
  navAgent = null;
  $("navResult").innerHTML = '<p class="muted">Build the agent to begin navigating.</p>';
  setupEndpoints();
  buildEdgeList();
  runSearchNow();
}

$("generateMap").addEventListener("click", () => {
  if (!mapSeedInput.value.trim()) {
    mapSeedInput.classList.add("invalid");
    $("autoMapNote").textContent = "Enter a map seed, or use 1 for the default reproducible map.";
    return;
  }
  mapSeedInput.classList.remove("invalid");
  if (!validateNumbers()) {
    $("autoMapNote").textContent = "Correct the highlighted location count or seed before generating.";
    return;
  }
  try {
    const environment = environmentSelect.value;
    const graph = generateEnvironmentMap(environment, {
      seed: Number(mapSeedInput.value),
      count: Number(locationCountInput.value),
    });
    activateCustomGraph(graph, `${ENVIRONMENT_TITLES[environment]} (automatic)`);
    $("autoMapNote").textContent =
      `Generated ${graph.size} connected locations for ${ENVIRONMENT_TITLES[environment]}. Press Run search or pick a Google place.`;
    $("mapNote").textContent = `Automatic ${ENVIRONMENT_TITLES[environment]} map; no file uploaded.`;
  } catch (error) {
    $("autoMapNote").textContent = `Could not generate the map: ${error.message}`;
  }
});

environmentSelect.addEventListener("change", () => {
  $("autoMapNote").textContent = `Ready to generate a ${ENVIRONMENT_TITLES[environmentSelect.value]} map.`;
});

$("mapFile").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    const graph = graphFromMapData(data);
    activateCustomGraph(graph, "Imported map", data.nodes.map((node) => node.name));
    $("mapNote").textContent = `Imported map: ${graph.name} (${graph.size} locations).`;
  } catch (error) {
    $("mapNote").textContent = `Could not import the map: ${error.message}`;
  }
});

$("exampleMap").addEventListener("click", () =>
  downloadText("example-map.json", JSON.stringify(EXAMPLE_MAP, null, 2), "application/json")
);

$("clearMap").addEventListener("click", () => {
  customGraph = null;
  customNodeOrder = [];
  mapSelect.querySelector('option[value="custom"]')?.remove();
  mapSelect.value = "romania";
  navAgent = null;
  setupEndpoints();
  buildEdgeList();
  runSearchNow();
  $("mapNote").textContent = "No map imported; using the map selected below.";
  $("mapFile").value = "";
});

/** Apply a real-world example setup and run the search. */
function applySearchExample({ map, algorithm, heuristic, compare = false }) {
  mapSelect.value = map;
  algorithmSelect.value = algorithm;
  setupEndpoints();
  if (heuristic) heuristicSelect.value = heuristic;
  buildEdgeList();
  runSearchNow();
  if (compare) compareAlgorithms();
}

$("exRomania").addEventListener("click", () =>
  applySearchExample({ map: "romania", algorithm: "astar", heuristic: "textbook" })
);
$("exCampus").addEventListener("click", () =>
  applySearchExample({ map: "campus", algorithm: "ucs", compare: true })
);
$("exTeaching").addEventListener("click", () =>
  applySearchExample({ map: "teaching", algorithm: "bfs" })
);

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

// Google Maps is optional and is only contacted after the user asks for a
// place.  The callback turns the picked place into a node in the current graph.
setupGooglePicker({
  iframe: $("googleMap"),
  interactive: $("interactiveGoogleMap"),
  placeInput: $("googlePlace"),
  roleSelect: $("locationRole"),
  button: $("pickGoogleLocation"),
  note: $("googleMapNote"),
  onPick: (pick) => {
    if (!validateNumbers()) throw new Error("correct the highlighted numeric inputs first");
    const role = pick.role || $("locationRole").value;
    let graph = graphForCurrent();
    if (mapSelect.value !== "custom") {
      // Preset graphs are recreated on each access.  Copy the selected preset
      // into the editable custom slot before adding a picked place.
      customGraph = graph;
      customNodeOrder = graph.locationOrder ?? graph.nodes;
      ensureCustomOption("Working map");
      mapSelect.value = "custom";
    }
    graph = customGraph;
    if (!customNodeOrder.length) customNodeOrder = graph.locationOrder ?? graph.nodes;
    const result = addPickedLocation(graph, pick);
    if (result.added && !customNodeOrder.includes(result.name)) customNodeOrder.push(result.name);

    const previousStart = startSelect.value;
    const previousGoal = goalSelect.value;
    fillSelect(startSelect, graph.nodes, role === "start" ? result.name : previousStart);
    fillSelect(goalSelect, graph.nodes, role === "goal" ? result.name : previousGoal);
    if (role === "start") startSelect.value = result.name;
    if (role === "goal") goalSelect.value = result.name;
    setupHeuristics();
    buildEdgeList();
    navAgent = null;
    $("navResult").innerHTML = '<p class="muted">Build the agent to begin navigating.</p>';
    $("mapNote").textContent =
      `${result.added ? "Added" : "Selected"} ${result.name}. Picked-place connections are estimates for this search demo.`;
    runSearchNow();
  },
});

setupEndpoints();
buildEdgeList();
runSearchNow();
