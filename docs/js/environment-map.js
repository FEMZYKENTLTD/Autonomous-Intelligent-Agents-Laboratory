// Automatic, reproducible location graphs for the Search Lab.
//
// These are teaching environments, not a routing service.  The generator makes
// a connected graph from a recognisable set of places in each environment.  No
// map file, account or network request is needed.

import { LocationGraph } from "./search.js";
import { rng } from "./rng.js";

export const ENVIRONMENT_TITLES = {
  campus: "University campus",
  office: "Office building",
  hospital: "Hospital",
  city: "City neighbourhood",
};

const CONFIG = {
  campus: {
    title: "University campus",
    units: "metres",
    spacing: 120,
    names: [
      "Main Gate", "Admin Block", "Library", "Lecture Hall", "Computer Lab",
      "Engineering", "Innovation Hub", "Science Block", "Health Centre",
      "Sports Complex", "Hostel", "Cafeteria",
    ],
  },
  office: {
    title: "Office building",
    units: "metres",
    spacing: 80,
    names: [
      "Reception", "Open Office", "Meeting Room", "Server Room", "Break Room",
      "Executive Office", "Finance", "Human Resources", "Design Studio",
      "Archives", "Loading Bay", "Rooftop Terrace",
    ],
  },
  hospital: {
    title: "Hospital",
    units: "metres",
    spacing: 100,
    names: [
      "Main Entrance", "Reception", "Outpatient Clinic", "Laboratory", "Pharmacy",
      "Emergency", "Ward A", "Ward B", "Operating Theatre", "Radiology",
      "Cafeteria", "Staff Room",
    ],
  },
  city: {
    title: "City neighbourhood",
    units: "kilometres",
    spacing: 1.5,
    names: [
      "Home", "School", "Market", "Clinic", "Train Station", "Park",
      "Shopping Mall", "Stadium", "Library", "Bus Stop", "Restaurant",
      "Community Centre",
    ],
  },
};

function isKilometres(units) {
  return units === "kilometres" || units === "km";
}

function roundedCost(value, units) {
  // Keep city distances useful at a small scale while retaining metre-scale
  // costs for buildings.  A positive cost also keeps the heuristics well-defined.
  const precision = isKilometres(units) ? 10 : 1;
  return Math.max(isKilometres(units) ? 0.1 : 1, Math.round(value * precision) / precision);
}

/**
 * Generate a connected environment graph.
 *
 * @param {string} environment one of ENVIRONMENT_TITLES
 * @param {{seed?: number|string, count?: number}} options
 * @returns {LocationGraph}
 */
export function generateEnvironmentMap(environment = "campus", { seed = 1, count = 8 } = {}) {
  const config = CONFIG[environment];
  if (!config) throw new Error(`unknown environment: ${environment}`);
  const size = Number(count);
  if (!Number.isInteger(size) || size < 4 || size > config.names.length) {
    throw new Error(`choose between 4 and ${config.names.length} locations`);
  }

  // A separate stream makes the same environment and seed reproducible without
  // changing the random streams used by the vacuum and learning labs.
  const random = rng(`environment-map:${environment}:${seed}`);
  const columns = Math.ceil(Math.sqrt(size * 1.35));
  const points = config.names.slice(0, size).map((name, index) => {
    const row = Math.floor(index / columns);
    const column = index % columns;
    const jitter = config.spacing * 0.12;
    return {
      name,
      x: column * config.spacing + (random.random() - 0.5) * jitter,
      y: row * config.spacing + (random.random() - 0.5) * jitter,
    };
  });

  const graph = new LocationGraph(`${config.title} (automatic)`, false, config.units);
  graph.environment = environment;
  graph.locationOrder = points.map((point) => point.name);
  for (const point of points) graph.addNode(point.name, point.x, point.y);

  // A chain guarantees connectivity.  Nearest-neighbour connections then add
  // alternatives, making the difference between BFS, DFS, UCS and A* visible.
  const links = new Map();
  const connect = (a, b) => {
    if (a === b) return;
    const key = [a.name, b.name].sort().join("|");
    if (links.has(key)) return;
    const distance = Math.hypot(a.x - b.x, a.y - b.y);
    links.set(key, [a.name, b.name, roundedCost(distance, config.units)]);
  };
  for (let i = 1; i < points.length; i++) connect(points[i - 1], points[i]);
  for (const point of points) {
    const nearest = points
      .filter((other) => other !== point)
      .sort((a, b) => Math.hypot(point.x - a.x, point.y - a.y) - Math.hypot(point.x - b.x, point.y - b.y));
    for (const other of nearest.slice(0, 2)) connect(point, other);
  }
  for (const [u, v, cost] of links.values()) graph.addEdge(u, v, cost);
  return graph;
}

function hashName(name) {
  let hash = 2166136261;
  for (const character of String(name)) {
    hash ^= character.codePointAt(0);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function distanceInUnits(a, b, units) {
  const toRadians = (degrees) => degrees * Math.PI / 180;
  const dLat = toRadians(b.lat - a.lat);
  const dLng = toRadians(b.lng - a.lng);
  const lat1 = toRadians(a.lat);
  const lat2 = toRadians(b.lat);
  const h = Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLng / 2) ** 2;
  // Clamp floating-point roundoff before taking the square root.
  const clamped = Math.min(1, Math.max(0, h));
  const metres = 6371000 * 2 * Math.atan2(Math.sqrt(clamped), Math.sqrt(1 - clamped));
  return units === "metres" ? metres : metres / 1000;
}

function graphSpacing(graph) {
  const nodes = graph.nodes;
  if (nodes.length < 2) return 100;
  const distances = [];
  for (let i = 0; i < nodes.length; i++) {
    const [x, y] = graph.position(nodes[i]);
    for (let j = i + 1; j < nodes.length; j++) {
      const [otherX, otherY] = graph.position(nodes[j]);
      distances.push(Math.hypot(x - otherX, y - otherY));
    }
  }
  const positive = distances.filter((distance) => distance > 0);
  return positive.length ? Math.max(1, Math.min(...positive)) : 100;
}

/**
 * Add a place selected through Google Maps to a graph.
 *
 * The first picked place is placed just outside the drawing bounds.  Further
 * picked places use their latitude/longitude relative to the first one.  If
 * both ends have coordinates, their connecting cost is the straight-line
 * distance; otherwise the lab uses a clearly labelled estimate.  This is a
 * search demonstration, not turn-by-turn navigation.
 */
export function addPickedLocation(graph, pick) {
  const name = String(pick?.name ?? "").trim();
  if (!name) throw new Error("choose a place name first");
  const hasCoordinates = Number.isFinite(pick.lat) && Number.isFinite(pick.lng);
  if (!graph._geoPositions) graph._geoPositions = new Map();
  if (graph.has(name)) {
    if (hasCoordinates) graph._geoPositions.set(name, { lat: pick.lat, lng: pick.lng });
    return { name, added: false };
  }
  const oldNodes = graph.nodes;
  if (!oldNodes.length) throw new Error("the current map has no locations to connect to");

  const geoPositions = graph._geoPositions;
  const spacing = graphSpacing(graph);
  const xs = oldNodes.map((node) => graph.position(node)[0]);
  const ys = oldNodes.map((node) => graph.position(node)[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const hash = hashName(name);
  let x = maxX + spacing * (0.7 + (hash % 100) / 100);
  let y = minY + ((maxY - minY) || spacing) * ((hash >>> 8) % 100) / 100;

  if (hasCoordinates) {
    const first = geoPositions.entries().next().value;
    if (first) {
      const [originName, origin] = first;
      const [originX, originY] = graph.position(originName);
      // One drawing unit is approximately one metre for building maps and one
      // kilometre for city maps.  Relative positions remain useful when the
      // second place is picked later.
      const scale = isKilometres(graph.units) ? 0.001 : 1;
      x = originX + (pick.lng - origin.lng) * 111320 * scale;
      y = originY - (pick.lat - origin.lat) * 110540 * scale;
      if (oldNodes.some((node) => {
        const [nx, ny] = graph.position(node);
        return Math.hypot(x - nx, y - ny) < spacing * 0.05;
      })) {
        x += spacing * 0.25;
        y += spacing * 0.25;
      }
    }
    geoPositions.set(name, { lat: pick.lat, lng: pick.lng });
  }

  graph.addNode(name, x, y);
  const nearest = oldNodes
    .map((node) => {
      const [nx, ny] = graph.position(node);
      return { node, distance: Math.hypot(x - nx, y - ny) };
    })
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 2);
  for (const { node } of nearest) {
    let cost;
    if (hasCoordinates && geoPositions.has(node)) {
      cost = distanceInUnits(pick, geoPositions.get(node), graph.units);
    } else {
      const [nx, ny] = graph.position(node);
      cost = Math.hypot(x - nx, y - ny);
    }
    graph.addEdge(name, node, roundedCost(cost, graph.units));
  }

  // If two picked places have real coordinates, also connect them directly
  // when no estimated edge already exists.
  if (hasCoordinates) {
    for (const node of oldNodes) {
      if (!geoPositions.has(node) || graph.hasEdge(name, node)) continue;
      const cost = distanceInUnits(pick, geoPositions.get(node), graph.units);
      graph.addEdge(name, node, roundedCost(cost, graph.units));
    }
  }
  return { name, added: true };
}
