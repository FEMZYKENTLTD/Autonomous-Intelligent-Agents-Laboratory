# User guide

AIAL runs as a Streamlit web application. Start it as described in the
[README](../README.md) and open the address it prints (usually `http://localhost:8501`).
The left sidebar organises the application into three groups:

| Sidebar group | Pages |
| --- | --- |
| Laboratory | Home, Intelligent Agent Architectures |
| Experiments | Vacuum Cleaner Simulation, Destination Search, Search Algorithm Comparison, Learning Agent Laboratory, Agent Performance Analytics |
| Reference | Educational Resources, Project Documentation, About AIAL |

The Home page summarises the project; every experiment starts there.

![Home page of AIAL](screenshots/home.png)

## 1. Intelligent Agent Architectures

A reference page for each of the five agent architectures. The top table compares them; each
architecture then has its own tab with a diagram of the **perceive → think → act** loop, the
pseudocode, assumptions and how to build a working agent from it. Each tab has a
**Run the demonstration** toggle that drives the agent through the classic vacuum-cleaner world
one step at a time and explains every decision.

The tabs are the theory; the experiment pages are where the same agents are evaluated.

## 2. Vacuum Cleaner Simulation

The first practical. Configure the environment, pick an agent, run it and see exactly how it
decides.

**Environment.** The *Building* selector offers:

- **Preset** - the classic two-room world, a studio flat, an apartment, an office floor or a
  corridor maze;
- **Random** - a randomised floor of the chosen size (width and height up to 30 × 30), with a
  wall density slider and a dirt ratio;
- **Upload JSON** - paste or load a scenario description; the app reports whether it parsed.

Additional *Environment options* are the number of dirt units per room (1-3), a toggle for
randomly re-dirtying rooms, the battery size and the sensor range (local, or full information
about the whole building).

**Agent.** A selector lists all five agents. The chosen agent's configuration is shown beside it
(for the utility agent the weight profile; for the learning agent the state representation and
the hyper-parameters).

**Controls.** The simulation can be **Started**, **Paused**, resumed, **Stepped** one action, or
**Run to end**. A slider sets the speed. **Reset** returns the world to its starting state.

![Running the vacuum simulation](screenshots/vacuum_simulation.png)

**Changing the world while the agent works.** The controls *Add dirt*, *Add obstacle*,
*Remove obstacle* and *Let the agent look again* modify the environment at any point. Adding or
removing dirt changes the percept the agent sees; obstacles change the map. *Let the agent look
again* re-runs the perception step so a new observation reaches the decision rule. This is where
the difference between a model-based and a simple reflex agent becomes visible: the model-based
agent can tell that a previously clean room became dirty (or that a passage it knew is now blocked),
while the reflex agent only sees the current room.

**Inside the agent.** The *Agent's internal state* panel shows what the agent currently believes
about the world - the map it has built, the dirt it has seen and the energy it has spent. For the
model-based, goal-based and utility-based agents this is exactly the state space of the theory.
The *Action history* panel explains each step: what the agent observed, what it knew, its
objective, the actions available, the action it chose, the reason, the outcome and what it
considers next. The log is downloadable as CSV, and the current scenario can be exported as JSON.

**Compare all five agents.** This tab runs every agent over the same building and shows the
performance measure next to each one: carpet cleaned, actions used, energy consumed, waste of
empty sucks and the percentage of the floor covered. The tab also lists the assumptions behind
the measure, so the numbers can be read with the right expectations.

![Comparing the agents](screenshots/vacuum_comparison.png)

**Energy and rules.** A short summary of the energy model and the action rules, and of what each
architecture is allowed to know.

## 3. Destination Search

The second practical. Build a problem, run a search, move the agent along the route and let it
replan when it discovers a blocked connection.

**Problem.** The *Map* selector offers the university campus, the Romania road map, the teaching
graph and a generated grid building, or *Upload* a graph as JSON. The *Start* selector names the
origin; *Destination* names the goal.

The static browser lab at `docs/search.html` also provides an **Automatic environment map** workflow:
choose campus, office, hospital or city, a location count and a seed, then generate a connected graph
without uploading a file. Its **Google Maps** picker can add a place as the start, destination or an
additional node. The embedded no-key mode uses place search; interactive click-to-pick requires an
API key configured by the site owner. Picked-place connection costs are estimates, not turn-by-turn
road directions.

**Obstacles and blocked paths.** Passages can be blocked in three ways:

- **Blocked connections** - a set of graph edges that cannot be traversed;
- **Blocked locations** - whole locations that cannot be entered;
- **Hidden blockages** - edges that the agent does not know about. The agent discovers one only
  when it stands next to the blocked edge, at which point it searches again.

**Algorithm and heuristic.** The algorithm selector offers BFS, DFS, UCS and A*. The A* heuristic
selector offers the straight-line, Manhattan and textbook heuristics, a zero heuristic (A* becomes
uniform-cost search) and a deliberately inadmissible over-estimate, so the effect of an
inadmissible heuristic can be observed on the cost of the route found.

![Replanning after a blocked path](screenshots/destination_replanning.png)

**Tabs.**

- **Agent journey** - the map with the route the agent actually walked, the marked blockages and
  the distance walked;
- **Search trace** - the frontier and the expanded nodes of the current search, step by step,
  with the number of expansions;
- **Heuristic check** - the heuristic value of every location against the optimal cost, which is
  how admissibility is demonstrated.

![The search trace](screenshots/destination_search_trace.png)

## 4. Search Algorithm Comparison

Runs BFS, DFS, UCS and A* on the same problem and reports cost, moves, nodes expanded, generated
nodes, frontier size and time for each. The *Timing repetitions* setting repeats each algorithm
to give a stable measurement of the search overhead.

![Comparing the search algorithms](screenshots/algorithm_comparison.png)

## 5. Learning Agent Laboratory

**Vacuum cleaning (Q-learning).** Choose the building, the number of episodes, and the learning
rate α, discount γ and exploration rate ε. Choose the state representation:

- **Local features** - the features the agent can actually compute from its local sensors (dirt
  in the current room, walls and carpets around it, and whether the neighbouring rooms are dirty).
  The table is only valid when the agent has the sensors to observe those features.
- **Exact layout state** - the full grid and dirt configuration. This state is small and fully
  observable, but is not available to a local-sensor agent.

Press **Train**. The page shows the reward over training, the held-out completion percentage at
each checkpoint, and the Q-table for a chosen state. Then **Learn the route** shows the policy
the agent has learned, and the number of actions it now takes.

![Training and inspecting the Q-learning agent](screenshots/learning_q_learning.png)

**Route learning.** The agent learns which connection to take from each location on a graph,
without being given a map or a heuristic. Checkpoints are evaluated as it trains.

**Imitation.** **Train both trees** trains a decision tree on the actions of the goal-based agent
and compares it with a tree trained *without* the guidance feature. Both trees can be evaluated on
held-out buildings, and the difference between them is what the guidance feature contributes.

## 6. Agent Performance Analytics

**Five agents across many buildings.** The number of buildings and the configuration are chosen
first; the page then runs every agent over each building and shows, per agent, the completion
percentage, the number of actions, energy, coverage and the waste of empty sucks. The result
table can be downloaded as CSV.

**Search across all pairs.** Runs every algorithm over every start-destination pair of a map and
reports the proportion of pairs solved, the proportion in which the cheapest route is found, the
mean and worst cost ratio against the optimal solution, and the mean number of nodes expanded.
The *Run all-pairs benchmark* button starts it.

![The analytics benchmark](screenshots/analytics.png)

## 7. Educational Resources

Reference material in six tabs: **Core concepts** (agent, environment, percept, action, the
perceive-think-act loop, PEAS), **PEAS and environment** (how the two exercises are described
in PEAS terms, with their environment properties), **Agents**, **Search**, **Q-learning** and
**References** (the full bibliography).

## 8. Project Documentation

The repository documents, read from the checkout: this user guide, the design, architecture and
testing documents, the results and the practical report. Choose a document from the list; Mermaid
diagrams are shown as source (GitHub renders them as diagrams) and repository images are displayed
where they appear. If the report has been generated, a **Download the practical report (DOCX)**
button is shown at the top.

## Tips

- **Watch the decision log, not only the grid.** The decision panel is the place where the
  architectures differ most: it shows the information each one used.
- **Change the world mid-run.** Adding dirt or an obstacle while the agent is running shows how
  each architecture reacts to a world that changes under it.
- **Compare on the same building.** The vacuum comparison tab and the analytics page run every
  agent over the identical floor, so their numbers are directly comparable.
- **Look at the heuristic check.** It shows why A* is optimal with an admissible heuristic and how
  an inadmissible one changes the cost.
