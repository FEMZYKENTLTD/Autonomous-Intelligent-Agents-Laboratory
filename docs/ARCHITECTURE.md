# Architecture

AIAL is a Streamlit application built as a small, layered Python package. This document describes
the layering, the data flow through a run, and how to extend the project.

## 1. Layout

```text
app.py                       Streamlit entry point; adds src/ to sys.path and calls main()
src/aial/
  core/                      The interface every agent and environment share
    exceptions.py            Configuration errors
    actions.py               Action enum, moves, positions, direction helper
    percept.py               Percept, CellObservation
    decision.py              Decision, Candidate, ActionResult - what an agent reports about its step
    agent.py                 Agent base class, Goal
  environments/              The worlds the agents live in
    grid.py                  GridLayout: walls, obstacles, carpet, parsing
    vacuum_world.py          The vacuum environment and its energy model
    scenarios.py             Preset buildings, random generation, JSON scenarios
    graph.py                 LocationGraph: weighted locations and connections
    maps.py                  Campus, Romania and teaching graphs; grid_graph()
  agents/                    The five architectures
    model.py                 WorldModel: internal state built from percepts only
    simple_reflex.py         Agent 1
    model_based.py           Agent 2
    goal_based.py            Agent 3
    utility_based.py         Agent 4
    learning_agent.py        Agent 5
    describe.py              Text of a percept for the decision log
    registry.py              create_agent(): name → agent
  algorithms/
    search.py                BFS, DFS, UCS, A*
    result.py                SearchResult and SearchStep (frontier trace)
    heuristics.py            Heuristics and admissibility/consistency checks
  navigation/
    comparison.py            Runs all algorithms on one problem, with timing
    navigator.py             DestinationSearchAgent: search, move, discover, replan
  learning/
    q_learning.py            QTable, epsilon-greedy selection, linear epsilon decay
    encoders.py              State representations (exact layout, local features)
    vacuum_training.py       Reward model, training loop, evaluation
    navigation_training.py   Q-learning for routes
    imitation.py             Decision-tree learning from the goal-based agent
  vacuum/
    simulation.py            VacuumSimulation: the agent-environment loop, step control
    comparison.py            Performance measure, and running all five agents on one building
  analytics/
    tables.py                Result tables and CSV
    benchmark.py             Multi-building and all-pairs benchmarks
  content/
    diagrams.py              Diagram sources (Mermaid and DOT)
    theory.py                Textbook definitions, PEAS, environment properties, references
  interface/
    app.py, pages_registry.py, links.py    Page navigation and sidebar
    state.py                 Session-scoped state (current environment, agent, runs)
    figures.py               Plotly figures and the shared grid renderer
    components.py            Map, decision log, controls
    replay.py                Step-by-step replay of an agent
    views/                   One module per page (home, architectures, vacuum, destination,
                             comparison, learning, analytics, education, documentation, about)
tests/                       Unit and integration tests
scripts/                     Experiment, screenshot, report and packaging tooling
docs/                        Documentation, results, diagrams, screenshots, report
```

## 2. Layering

The intent is a layered design:

```text
interface  →  agents / learning / algorithms / analytics
                ↑
            environments
                ↑
                core
```

- **`core`** knows nothing about any particular agent or environment. It defines `Percept`,
  `Action`, `Decision` and the `Agent` base class.
- **`environments`** knows the worlds and the ground truth; it produces `Percept`s and accepts
  `Action`s. It does not import any agent.
- **`agents`** and **`learning`** implement behaviour against `core` and `environments`.
- **`algorithms`** and **`navigation`** are the search machinery, used by the navigation agents
  and by the comparison benchmarks.
- **`vacuum`** and **`analytics`** run the loops and measure performance; they depend on agents
  and environments but nothing depends on them.
- **`interface`** renders everything and is the only layer that imports Streamlit.

**Two exceptions, stated honestly.** There is one upward import from `core`-adjacent domain code
into `agents` (`learning/encoders.py` refers to `agents.model.WorldModel` only under
`TYPE_CHECKING`, and `agents/learning_agent.py` imports the encoders), and one from `learning` into
`vacuum` (`learning/imitation.py` imports `vacuum.simulation` to drive the teacher). The first is
an annotation-only reference kept out of the runtime import cycle; the second is a deliberate
choice - the imitation teacher needs the complete simulation loop, and the simulation loop is
already a thin, general runner. The layering is therefore *mostly* clean rather than strictly
enforced, and the imports are the reason: adding a strict dependency check would require moving the
teacher into the environments layer.

## 3. Data flow

**One step of the vacuum simulation.**

```text
environment.sense(agent)  →  Percept
                              ↓
                        agent.decide(percept)
                              ↓
                        Decision(observation, knowledge, objective,
                                 candidates, action, rule, reason, next)
                              ↓
                     environment.execute(action)  →  ActionResult(message, changed)
                              ↓
                        environment.sense(agent) again → next step
```

The `Decision` object is the single place where an agent explains itself. It is produced by
every agent, so the *Action history* panel and the architecture replay are written once against
it.

**A search run.** `LocationGraph` is filtered to remove blocked connections, the algorithm
(BFS/DFS/UCS/A*) returns a `SearchResult` carrying the route, the cost, the number of nodes
expanded and generated, the maximum frontier and the `SearchStep` list used to draw the trace.
The navigator wraps a search in a movement loop: it moves along the route, checks for a hidden
blockage when it stands next to one, and searches again if so.

**A training run.** The reward model defines the critic; `vacuum_training` runs episodes in the
environment with the epsilon-greedy policy, recording the reward, the number of states, the number
of Q-updates and the held-out performance at checkpoints. Evaluation replays the greedy policy
without exploration.

## 4. State and configuration

Session state (`interface/state.py`) holds the current environment configuration, the chosen
agent and its settings, and the runs being displayed, so that changing a selector does not destroy
the results already on screen. Everything is recomputed from the configuration on demand; there is
no database.

Scenarios are plain data: a building is a grid (with walls, obstacles and carpet) plus dirt and
options, and can be serialised to and from JSON. This is what the *Upload JSON* control uses, and
what `scripts/` uses to make runs reproducible.

## 5. Determinism

Every experiment is seeded. The environment uses a `random.Random` instance seeded from the
configuration, and the search algorithms explore neighbours in a fixed (alphabetical) order. Two
runs of the same script therefore produce the same numbers, which is what allows
[docs/RESULTS.md](RESULTS.md) to be generated rather than typed.

## 6. Extending the project

**Add an agent.** Implement a class deriving from `aial.core.agent.Agent` with `kind`, `name`,
`default_settings()` and `decide()`. Register it in `agents/registry.py`. It is then available in
the vacuum simulation, the comparison tab and the analytics benchmarks without further changes,
because those all go through the registry.

**Add a building.** Add a scenario to `environments/scenarios.py` (a preset) or supply a JSON
scenario at runtime. Nothing else changes: the grid, the simulation loop and the agents all work
on the generic scenario type.

**Add a search algorithm.** Implement the same interface as the four in `algorithms/search.py`
(neighbour expansion and a `SearchResult`), then add it to the algorithm list and to the
comparison page.

**Add a state representation for learning.** Implement `StateEncoder` from
`learning/encoders.py`. The training and evaluation loops then pick it up through the
`representation` setting.

**Add a page.** Add a `render()` view in `interface/views/`, register it in
`interface/pages_registry.py` with its title, group and URL path. The sidebar, navigation and the
documentation index update from the registry.

**Add a benchmark.** The analytics pages use `analytics/benchmark.py`; a new benchmark is a
function returning rows of results, rendered by the existing table component and exported with the
existing CSV helper.

## 7. Tooling

| Script | Purpose |
| --- | --- |
| `scripts/reproduce_results.py` | Regenerates `docs/RESULTS.md` and `docs/results/results.json` (seeded) |
| `scripts/capture_screenshots.py` | Starts the app headlessly and captures the screenshots in `docs/screenshots/`, with assertions |
| `scripts/build_report.py` | Builds `docs/AIAL_Practical_Report.docx` from `results.json`, the diagrams and matplotlib charts |
| `scripts/package_zip.py` | Builds `AIAL.zip` with the source, docs and scripts |

See [docs/TESTING.md](TESTING.md) for the test suite and [docs/RESULTS.md](RESULTS.md) for the
measurements.
