# Autonomous Intelligent Agents Laboratory

*AIAL · CSE 437 practical*

An interactive artificial intelligence laboratory for designing, simulating and evaluating
autonomous intelligent agents through environmental perception, decision-making, vacuum-cleaning
automation, goal-directed navigation, reinforcement learning and intelligent search algorithms.

**Aim:** to develop an intelligent agent capable of observing its environment and selecting
appropriate actions.

![The vacuum-cleaner simulation: the real building, the agent's own model of it and the explanation of its last decision](docs/screenshots/vacuum_simulation.png)

## Contents

- [Quick start](#quick-start)
- [Web app (GitHub Pages)](#web-app-github-pages)
- [The two practical exercises](#the-two-practical-exercises)
- [The five agent architectures](#the-five-agent-architectures)
- [What the application does](#what-the-application-does)
- [Results](#results)
- [Project structure](#project-structure)
- [Testing and reproducing the results](#testing-and-reproducing-the-results)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [References](#references)
- [Licence](#licence)

## Quick start

You need Python 3.11 or newer.

```bash
git clone https://github.com/FEMZYKENTLTD/Autonomous-Intelligent-Agents-Laboratory.git
cd Autonomous-Intelligent-Agents-Laboratory
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. No database or account is
needed.

## Web app (GitHub Pages)

The web app lives in `docs/` and is a self-contained client-side application with the same
agents, environments, search algorithms and Q-learning, ported to JavaScript. It computes entirely
in the browser: no server, database or account is needed. GitHub Pages publishes the `docs/`
folder of this repository as the site.

- `index.html` - overview, lab links and assignment details
- `vacuum.html` - step or run any of the five agents on a building
- `search.html` - BFS, DFS, UCS and A* with search traces and hidden-block navigation
- `compare.html` - all five agents side by side
- `learning.html` - train and test an exact-layout or local-feature Q-learning policy

Every page opens with a "What is this?" explanation and a "How to use" checklist, and every input
has a short explanation under it (for example Rows, Columns and Seed). Advanced options include
battery limits and re-appearing dirt in the vacuum lab, an agent-knowledge map, algorithm and
heuristic comparison in the search lab, agent selection and CSV export in the comparison, and a
Q-table inspector plus unseen-building evaluation in the learning lab. Runs can be exported as JSON
or CSV.

For real-world use, each lab has one-click example setups (office cleaning, a Romania route, a
campus comparison, policy transfer). The Vacuum Lab also imports your own floor plan as JSON, and
the Search Lab imports your own location map as JSON; both pages link a downloadable example file
showing the format. Numeric inputs are validated against their documented ranges.

You do **not** need a map file for the Search Lab. **Automatic environment map** generates a
connected campus, office, hospital or city graph from a seed and location count. **Pick a place
with Google Maps** can add a place as the start, destination or another node. The no-key workflow
uses Google's embedded place search; click-to-pick on an interactive map is enabled only when the
site owner configures `globalThis.AIAL_GOOGLE_MAPS_API_KEY`. Picked-place connections are estimates
for the search demonstration, not turn-by-turn road directions. Google is contacted only when the
picker is used.

To try it locally, serve the folder with any static file server, for example:

```bash
python -m http.server 8000 --directory docs
```

The JavaScript random generator reproduces CPython's `random.Random` exactly (including SHA-512
based string seeds), so seeded runs match the reference results in `docs/RESULTS.md`.

## The two practical exercises

### Exercise 1: vacuum-cleaner agent

The agent identifies whether its room is **dirty or clean** and selects an action: `SUCK`, `UP`,
`RIGHT`, `DOWN`, `LEFT` or `STOP`. The building can be a preset, random or uploaded floor plan
with walls, obstacles, carpets, up to three units of dirt per room, dirt that re-appears and a
limited battery. Sensors see the current room only, its neighbours too, or the whole building.
Every decision is explained from the variables the agent used to take it.

### Exercise 2: destination-search agent

The agent searches a weighted map for a destination with breadth-first, depth-first, uniform-cost
or A* search, moves along the route, discovers blocked connections when it arrives next to them
and replans.

![Replanning on the campus map: a blocked path (dashed red) forces a new route](docs/screenshots/destination_replanning.png)

## The five agent architectures

| Architecture | Remembers | Chooses by | Stops by itself |
| --- | --- | --- | --- |
| Simple reflex | Nothing | Condition-action rules on the current percept | Only when boxed in |
| Model-based reflex | A map of what it has seen | Rules over that map, backtracking when stuck | Yes |
| Goal-based | Map, goal and plan | A breadth-first plan to the nearest room violating the goal | Yes |
| Utility-based | Map and dirt estimates | Highest utility: dirt against energy, distance and time | Yes, when nothing is worth it |
| Learning (Q-learning) | Map and a table of action values | The action with the highest learned value | Yes, by a goal test |

The design of each one is described in [docs/DESIGN.md](docs/DESIGN.md).

## What the application does

| Page | What you can do there |
| --- | --- |
| Intelligent Agent Architectures | Read the theory, diagram and pseudocode of each architecture and replay it step by step |
| Vacuum Cleaner Simulation | Run any agent, watch its internal model, change the world mid-run, compare all five |
| Destination Search | Watch the journey and replanning, step through the search, check a heuristic |
| Search Algorithm Comparison | Run BFS, DFS, UCS and A* on one problem: cost, nodes expanded, time and memory |
| Learning Agent Laboratory | Train Q-learning on buildings or routes, inspect the Q-table, imitate a teacher with a decision tree |
| Agent Performance Analytics | Benchmark the agents on many random buildings and export the runs as CSV |
| Educational Resources | Core concepts, PEAS descriptions, environment properties and references |
| Project Documentation | These documents and the practical report |

The [user guide](docs/USER_GUIDE.md) walks through every page.

## Results

These figures come from `python scripts/reproduce_results.py`, which fixes every random seed.
The full tables are in [docs/RESULTS.md](docs/RESULTS.md).

**Vacuum cleaner, 100 random buildings, local sensors**

| Agent | Completion % | Actions until clean | Energy until clean |
| --- | --- | --- | --- |
| Simple reflex | 96 | 158.3 | 181.1 |
| Model-based reflex | 100 | 32.8 | 43.3 |
| Goal-based | 100 | 30.3 | 40.5 |
| Utility-based | 100 | 30.6 | 40.8 |
| Learning (Q-learning) | 100 | 31.3 | 41.6 |

*Until clean* averages cover completed runs only. The reflex agent cannot tell when it has
finished, so it keeps going until the 500-action limit.

**Destination search, all 182 start-destination pairs on the campus map**

| Algorithm | Cheapest route found % | Mean cost ÷ optimal | Mean nodes expanded |
| --- | --- | --- | --- |
| Breadth-first | 66.5 | 1.104 | 4.28 |
| Depth-first | 14.8 | 3.16 | 7 |
| Uniform-cost | 100 | 1 | 7 |
| A* | 100 | 1 | 2.96 |

**Learning.** Before training, the Q-learning agent with local features finishes 2.5 % of 40
held-out situations. After 1,500 episodes it finishes all of them, using 26.9 actions on average
(the goal-based planner uses 26.2).

![The learning laboratory: training curves and performance on held-out buildings](docs/screenshots/learning_q_learning.png)

## Project structure

![Layered architecture of AIAL](docs/diagrams/architecture.png)

```text
app.py                   Streamlit entry point
src/aial/
  core/                  actions, percepts, decisions, the agent interface
  environments/          vacuum world, grids, location graphs, maps and scenarios
  agents/                the five agent architectures and their internal model
  algorithms/            BFS, DFS, UCS, A* and heuristics
  navigation/            destination-search agent with replanning, algorithm comparison
  learning/              Q-learning, state encoders, supervised imitation
  vacuum/                simulation loop, performance measure, agent comparison
  analytics/             benchmarks and result tables
  content/               theory text and diagrams
  interface/             Streamlit pages, figures and components
tests/                   unit and integration tests
scripts/                 reproduce results, capture screenshots, build the report and ZIP
docs/                    documentation, results, diagrams, screenshots and report
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the parts fit together.

## Testing and reproducing the results

```bash
pip install -r requirements-dev.txt
python -m pytest                       # 185 tests
python -m pytest --cov                 # with branch coverage (93 %)
python scripts/reproduce_results.py    # docs/RESULTS.md and docs/results/results.json
python scripts/build_report.py         # docs/AIAL_Practical_Report.docx
python scripts/package_zip.py          # AIAL.zip
```

To re-capture the screenshots, run `playwright install chromium` once and then
`python scripts/capture_screenshots.py`; `python scripts/verify_pages.py` checks that every page
renders the expected content. [docs/TESTING.md](docs/TESTING.md) describes the tests.

## Documentation

- [User guide](docs/USER_GUIDE.md): every page of the application
- [Agent and algorithm design](docs/DESIGN.md): PEAS, the five agents, search and learning
- [Architecture](docs/ARCHITECTURE.md): modules, data flow and how to extend them
- [Testing](docs/TESTING.md): what is tested and how results are verified
- [Experimental results](docs/RESULTS.md): all measurements
- Practical report: `docs/AIAL_Practical_Report.docx`

## Limitations

- The environments are small and discrete. Apart from dirt that may re-appear, they are
  deterministic.
- The utility-based agent looks one target ahead and does not always beat the goal-based agent.
- The transferable learning state includes a hand-designed feature (the direction of the nearest
  unfinished room, found by path planning), so part of the problem-solving is not learned. Stopping
  is not learned either: a goal test ends the run.
- Tabular Q-learning does not scale to large state spaces, and its intermediate performance is
  noisy before it settles.
- The campus map and the vacuum-world buildings are fictional.

## References

- Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic
  determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics,
  4*(2), 100-107. https://doi.org/10.1109/TSSC.1968.300136
- Russell, S. J., & Norvig, P. (2021). *Artificial intelligence: A modern approach* (4th ed.).
  Pearson.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.).
  MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3-4), 279-292.
  https://doi.org/10.1007/BF00992698

The report gives the full reference list.

## Licence

MIT, see [LICENSE](LICENSE). The Romania road map follows the textbook example of Russell and
Norvig; its drawing coordinates and straight-line distances are as transcribed in
[aimacode/aima-python](https://github.com/aimacode/aima-python) (MIT licence).
