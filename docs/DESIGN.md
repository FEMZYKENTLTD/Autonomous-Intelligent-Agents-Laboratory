# Agent and algorithm design

This document describes how AIAL models the two practical exercises: the environment, the five
agent architectures, the search algorithms and the learning methods. Every claim here is
implemented in `src/aial/`; the experimental results quoted at the end come from
[docs/RESULTS.md](RESULTS.md).

## 1. The vacuum-cleaner world

The environment is a grid of rooms separated by walls. Cells can be walls, ordinary floors or
carpet (which is more expensive to move on). Rooms can hold dirt — up to three units per room —
and may contain obstacles. Some passages do not exist at all, and a room can be unreachable.

The environment holds the ground truth; agents never read it. They receive a `Percept` through
`sense()` and act through `execute()`.

**Actions** are `SUCK`, `UP`, `RIGHT`, `DOWN`, `LEFT` and `STOP`.

**Energy model**, in battery units:

| Action | Energy |
| --- | --- |
| Move into a hard-floor room | 1.0 |
| Move into a carpeted room | 2.0 |
| Bump into a wall or obstacle | 1.0 (the move fails) |
| SUCK (removes one dirt unit) | 2.0, also charged when the room is already clean |
| STOP | 0.0 |

**Sensors.** Three modes are available:

- **local** — the dirt, exits and floor type of the current room;
- **adjacent** — that, plus the same for the neighbouring rooms;
- **full** — complete information about the whole building.

The sensor mode is part of the experimental design, not an convenience: the difference between
`local` and `full` is what separates an agent that *must* learn from an agent that can plan
perfectly.

**Partial observability.** With local sensors the agent cannot know which rooms are dirty, or
where it has been, until it walks there. Dirt may also re-appear at random after being removed,
which means the agent's beliefs can become stale.

**Performance measure.** An episode ends when the agent declares the job done or hits the step
limit (500 actions by default, so a run is bounded). The measure reports:

- **Completion** — the percentage of runs in which every reachable room was left clean;
- **Declared done** — how often the agent stopped by itself (reflex agents never do);
- **Actions until clean / energy until clean** — averages over *completed* runs;
- **Coverage** — the percentage of the floor that was visited;
- **Wasted sucks** — SUCK actions that removed nothing.

![The vacuum-cleaning decision loop](docs/diagrams/vacuum_flow.png)

## 2. The five agent architectures

![The perceive–think–act loop shared by all five agents](docs/diagrams/perceive_loop.png)

All five agents implement the same interface: a `decide()` method that maps the current percept
(plus whatever state the agent keeps) to an action, and returns a `Decision` that records what
was observed, what the agent knew, the objective, the candidates, the chosen action, the rule
that produced it and the reasoning. The application renders that `Decision` in the *Action
history* panel, so every step is explained from the agent's own variables.

### 2.1 Simple reflex

The action depends only on the current percept. Three rules:

```text
IF status = Dirty                    THEN Suck
IF status = Clean AND an exit open  THEN Move through an open exit
IF status = Clean AND no exit open  THEN Stop
```

It stores nothing, so it cannot tell whether a room was already cleaned or whether the whole job
is finished. With a fixed movement order (`RIGHT, DOWN, LEFT, UP`) it loops; the random policy
eventually visits every room but still never stops. This is the textbook limitation of
reflex agents under partial observability, demonstrated rather than hidden.

### 2.2 Model-based reflex

The agent maintains an internal model of the world, built only from percepts: discovered rooms,
observed exits, observed dirt levels, visit counts and the movement history. It never sees the
ground truth, so its model can be wrong.

Rules over the current percept and that state:

```text
R1: IF current room is dirty                  THEN Suck
R2: IF a neighbouring room is known dirty    THEN move there
R3: IF a neighbouring room is unexplored      THEN explore it
R4: IF no neighbour needs attention          THEN backtrack along the history
R5: IF rooms still need checking but the history is exhausted
      THEN go to the least-visited neighbour
R6: IF no discovered room needs attention    THEN Stop
```

No search towards future states happens: the agent retraces its steps, which produces a
depth-first sweep of a partially observed building.

### 2.3 Goal-based

The agent has an explicit goal — *every accessible room explored and clean* — and tests it
against its model. When the goal is not met it plans ahead: a **breadth-first search** over the
internal model finds the shortest route to the nearest room that still violates the goal. The
plan is followed step by step and recomputed when it becomes invalid, for example when the
sensors show the target is already clean or an obstacle appears.

This is the agent that performs best on the metric that matters most in the experiments, and it
is the teacher for the imitation experiments.

### 2.4 Utility-based

Instead of a binary goal, every option is scored with an explicit utility function and the
highest wins. For a candidate target room *r*:

```text
U(r) = w_clean · C − w_remaining · (X − C)
       − w_movement · M − w_energy · E − w_distance · D − w_time · T
```

| Term | Meaning |
| --- | --- |
| `C` | cleaning effectiveness: expected dirt units the visit removes — the room's own dirt plus, for an unexplored room, the dirt expected in the rooms it is likely to reveal (the value of information) |
| `X` | expected dirt units in all reachable pending rooms |
| `M` | movement cost: floor-weighted cost of the cheapest known route |
| `D` | distance: number of moves on that route |
| `E` | energy consumed: `M + (own dirt) × SUCK energy`, in battery units |
| `T` | time: `D + own dirt`, in steps |

Stopping is an option too, scored by the dirt it would leave behind:

```text
U(stop) = − w_remaining · X
```

A target is worth visiting exactly when `(w_clean + w_remaining) · C` exceeds its costs.

The three weight profiles are:

| Profile | `cleaning` | `remaining` | `energy` | `movement` | `distance` | `time` |
| --- | --- | --- | --- | --- | --- | --- |
| Balanced | 10 | 20 | 0.5 | 0.5 | 0.2 | 0.2 |
| Thorough | 10 | 200 | 0.2 | 0.2 | 0.1 | 0.1 |
| Energy saver | 10 | 2 | 1.5 | 1.5 | 0.2 | 0.2 |

Beliefs adapt to the building: the dirt probability of an unseen room is estimated from the rooms
observed so far (Laplace's rule of succession), and the number of rooms an unexplored room
reveals from the agent's own exploration (rooms discovered per room explored).

The agent looks **one target ahead** and does not consider that visiting a room might make a
second target more or less valuable. On the buildings used here the resulting behaviour is
usually the same as the goal-based agent's; the difference shows up with scarce energy, where the
utility agent trades coverage for efficiency. This is a deliberate part of the demonstration, not
an implementation defect.

### 2.5 Learning (Q-learning)

The learning agent keeps a world model (to build its state) but *which action to take in each
state is learned from reward*, not hand-coded. In Russell and Norvig's terms:

- **performance element** — epsilon-greedy selection from the Q-table;
- **learning element** — the Q-learning update;
- **critic** — the reward model below;
- **problem generator** — epsilon exploration during training.

The Q-learning update is:

```text
Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

with `max_a' Q(s', a')` taken as 0 at a terminal state. Action selection is epsilon-greedy with
random tie-breaking, so an untrained table behaves as a uniform random walk rather than favouring
whichever action is listed first.

**Reward model.** The critic defines what is learned:

| Event | Reward |
| --- | --- |
| SUCK removes a dirt unit | +10 |
| SUCK in a clean room (wasted energy) | −2 |
| Move into a room | −(floor energy cost) |
| Bump into a wall or obstacle | −5 |
| A room becomes confirmed clean for the first time | +2 |
| All reachable rooms confirmed clean (episode ends) | +20 |

Each training episode re-draws the dirt at random, so the agent must learn behaviour that works
for any dirt distribution rather than memorise a route. Hitting the step limit truncates an
episode without treating it as terminal.

**Stopping is not learned.** A goal test ends the run, because the agent cannot observe the whole
building and cannot therefore know that nothing needs cleaning without planning.

## 3. State representations

The choice of state decides what Q-learning can and cannot learn. Two representations are
provided.

**Exact layout state** — `(room, set of rooms confirmed clean, is the current room dirty)`. With
independent random dirt this is a sufficient statistic, so the optimal policy for that building is
representable. The table grows as `2^rooms`, so it is limited to small buildings and does not
transfer to other layouts.

**Local features** — `(current room dirty, the four neighbouring exits, direction of the nearest
room still needing attention according to the agent's own map)`. This is tiny and it *transfers*
to unseen layouts, which is what makes it the interesting case. The cost is that part of the
problem-solving lives in the hand-designed **guidance** feature: the direction is computed by path
planning over the agent's model, so it is already the answer to "where should I go next".

This trade-off is disclosed wherever the state is displayed, and it is measured directly by the
imitation experiments (§6).

## 4. Search algorithms

All four operate on a `LocationGraph`, ignore blocked connections, and consider neighbours in
alphabetical order so results are deterministic.

| Algorithm | Structure | Guarantee |
| --- | --- | --- |
| BFS | FIFO queue, level by level; goal test applied as successors are generated | Path with the fewest connections; cheapest path only when all connections cost the same |
| DFS | LIFO stack with a visited set | Complete on finite graphs; no optimality guarantee |
| UCS | Priority queue on the path cost g(n) | Cheapest path with non-negative costs |
| A* | Priority queue on f(n) = g(n) + h(n); a node is re-opened if a cheaper route is found later | Cheapest path when h is admissible; consistency is not required |

**Heuristics.** A heuristic h is *admissible* if h(n) never exceeds the true cheapest cost h*(n)
to the goal, and *consistent* if h(u) ≤ c(u,v) + h(v) for every connection. The geometric
heuristics (straight-line and Manhattan) scale distances by the smallest cost-per-unit-distance
of any connection in the graph, which makes them consistent on any graph with non-negative costs
by the triangle inequality. The *textbook* heuristic is the straight-line table to Bucharest from
Russell and Norvig's example. A zero heuristic makes A* behave like UCS; the deliberately
inadmissible over-estimate (3× straight-line) is included so the cost of an inadmissible heuristic
can be observed directly.

The application reports for each run: whether a route was found, its cost, the ratio to the
optimal cost, the number of nodes expanded, the number generated and the maximum frontier size.

![The search decision loop](docs/diagrams/search_flow.png)

## 5. Destination-search agent

The navigator searches a weighted map for a destination, moves along the returned route, and
replans. It discovers a **hidden** blocked connection only when it stands next to the blocked
edge, at which point it searches again with the updated information. Three kinds of blockage are
supported: blocked connections (known in advance), blocked locations, and hidden blockages.

The evaluation of the navigator therefore includes both the route it is told to take (the search
result) and the route it actually walks (after replanning).

## 6. Learning methods

### Q-learning on routes

For destination search, the state is the current location, the actions are the open connections
and the reward is `−cost of the connection travelled` plus a bonus on reaching the destination.
With γ = 1 and an absorbing destination the optimal action values are
`bonus − (cheapest remaining cost)`, so a converged greedy policy follows a cheapest route. The
result is checked against uniform-cost search on every problem in the benchmark.

![The Q-learning decision loop](docs/diagrams/qlearning_flow.png)

### Supervised imitation

A decision tree (scikit-learn, depth ≤ 8) is trained on the decisions of the goal-based agent:
each decision becomes a labelled example, features → action. This contrasts with Q-learning —
supervised learning copies a teacher and needs labelled examples, reinforcement learning discovers
behaviour from reward alone. The tree is readable as text, which is itself part of the
demonstration.

The **guidance** features summarise the teacher's planning (the direction of the nearest
unfinished room). Removing them shows that a tree cannot reproduce a planning agent from purely
local observations: with guidance the tree reaches the teacher's performance, without it it does
not.

## 7. What the experiments show

The numbers below are all reproduced by `python scripts/reproduce_results.py`; the complete tables
are in [docs/RESULTS.md](RESULTS.md).

**Vacuum cleaning, 100 random buildings, local sensors.**

| Agent | Completion % | Actions until clean | Energy until clean |
| --- | --- | --- | --- |
| Simple reflex | 96 | 158.3 | 181.1 |
| Model-based reflex | 100 | 32.8 | 43.3 |
| Goal-based | 100 | 30.3 | 40.5 |
| Utility-based | 100 | 30.6 | 40.8 |
| Learning (Q-learning) | 100 | 31.3 | 41.6 |

The reflex agent never declares the job done; every other agent does. Averages over completed
runs only.

**Search, all 182 start–destination pairs on the campus map.**

| Algorithm | Cheapest route found % | Mean cost ÷ optimal | Mean nodes expanded |
| --- | --- | --- | --- |
| Breadth-first | 66.5 | 1.104 | 4.28 |
| Depth-first | 14.8 | 3.16 | 7 |
| Uniform-cost | 100 | 1 | 7 |
| A* | 100 | 1 | 2.96 |

BFS is optimal in path length but not in cost; DFS is neither; UCS and A* are optimal in cost and
A* expands the fewest nodes.

**Learning.** With local features and no training, the Q-learning agent finishes 2.5 % of the 40
held-out situations; after 1,500 episodes it finishes all of them in 26.9 actions on average
against the goal planner's 26.2. With the exact state on the studio building it reaches 100 %
completed in 11.2 actions, the same as the planner and the optimum for an agent that cannot see
dirt elsewhere.

**Caveats, stated plainly.**

- The utility-based agent does not dominate the goal-based agent. It differs only when it has full
  information and energy is scarce.
- The Balanced and Thorough weight profiles give identical numbers in every table, because on
  these buildings no target is ever rejected by a cost term under either profile.
- The Energy saver profile completes only 32 % of the random buildings: it deliberately trades
  coverage for energy.
- The imitation tree without the guidance feature completes 67.5 % of held-out buildings, against
  100 % with it. The difference is the hand-designed planning feature, not something the tree
  learned.
- Held-out completion during Q-learning training is noisy before it settles; the learning should
  not be described as smoothly convergent.
