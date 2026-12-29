"""Theory of agents, search and Q-learning, kept separate from the implementation.

Each entry distinguishes the textbook definition from how AIAL implements it
(the ``implementation`` field).
"""

from __future__ import annotations

CONCEPTS: list[tuple[str, str, str]] = [
    # (term, definition, example in AIAL)
    ("Agent", "Anything that perceives its environment through sensors and acts on it through "
     "actuators.", "A vacuum cleaner that senses dirt and moves or sucks."),
    ("Environment", "Everything outside the agent that it perceives and acts upon.",
     "A grid building with rooms, walls, obstacles and dirt."),
    ("Percept", "The agent's sensor input at one instant.",
     "Room B2 is Dirty; open exits: UP, LEFT."),
    ("Percept sequence", "The complete history of everything the agent has perceived.",
     "All percepts since the run started; only memory-keeping agents can use it."),
    ("Action", "Something the agent can do that may change the environment.",
     "UP, RIGHT, DOWN, LEFT, SUCK, STOP."),
    ("Agent function", "The abstract mapping from percept sequences to actions.",
     "Implemented concretely by each agent program's decide() method."),
    ("Agent program", "The concrete implementation of the agent function.",
     "A Python class such as GoalBasedAgent."),
    ("Performance measure", "The objective criterion by which the environment judges the "
     "agent's behaviour.", "Completion, actions, energy, coverage, wasted actions."),
    ("Rationality", "Choosing the action expected to maximise the performance measure given the "
     "percept sequence and built-in knowledge.", "Not the same as omniscience."),
    ("Goal", "A description of desirable states.", "Every accessible room explored and clean."),
    ("Utility", "A numerical measure of how desirable a state or outcome is, allowing "
     "trade-offs.", "Dirt removed minus weighted energy, distance and time."),
    ("Learning", "Improving future performance from experience.",
     "Q-learning updates action values from rewards."),
    ("State representation", "How the situation is encoded for decision making.",
     "(room, rooms confirmed clean, current room dirty?) or local features."),
    ("Partial observability", "The sensors do not reveal the whole state of the environment.",
     "Dirt elsewhere is unknown until the room is sensed."),
]  # fmt: skip

PEAS: dict[str, dict[str, str]] = {
    "Vacuum cleaner (Exercise 1)": {
        "Performance measure": "All accessible dirt removed; few actions; little energy; no "
        "wasted suction.",
        "Environment": "Grid of rooms with walls, obstacles, carpets and dirt (which may "
        "re-appear).",
        "Actuators": "Wheels (UP, RIGHT, DOWN, LEFT), suction (SUCK), STOP.",
        "Sensors": "Position, dirt sensor, exit/obstacle sensor, bump sensor, battery gauge; "
        "optionally a camera seeing adjacent or all rooms.",
    },
    "Destination search (Exercise 2)": {
        "Performance measure": "Reach the destination with the lowest total travel cost, "
        "expanding few nodes.",
        "Environment": "Locations joined by weighted connections, some possibly blocked.",
        "Actuators": "Move along an open connection; stop.",
        "Sensors": "Current location; status of the connections leaving it.",
    },
}

ENVIRONMENT_PROPERTIES: list[tuple[str, str, str]] = [
    # (property, vacuum world, destination search)
    ("Observability", "Partial (local sensor); full optional", "Partial (hidden blockages)"),
    ("Agents", "Single agent", "Single agent"),
    ("Determinism", "Deterministic moves; dirt may re-appear at random", "Deterministic"),
    ("Episodic/sequential", "Sequential", "Sequential"),
    ("Static/dynamic", "Static, or dynamic with dirt spawning", "Static"),
    ("Discrete/continuous", "Discrete", "Discrete"),
    ("Known/unknown", "Rules known; layout initially unknown", "Map known, blockages unknown"),
]

AGENT_THEORY: list[dict] = [
    {
        "kind": "simple_reflex",
        "title": "Simple Reflex Agent",
        "definition": "Selects actions on the basis of the current percept only, ignoring the rest "
        "of the percept history.",
        "operation": "Interpret the percept, find the first condition-action rule whose condition "
        "matches, and perform that rule's action.",
        "perception": "Dirt status of the current room and which exits are open.",
        "state": "None.",
        "decision": "Condition-action (if-then) rules.",
        "action_selection": "Dirty: Suck. Clean: move through an open exit (random or fixed "
        "priority). No exit: Stop.",
        "example": "A thermostat, or 'if the room is dirty then suck'.",
        "advantages": [
            "Very simple, fast and transparent.",
            "Constant memory: nothing is stored.",
            "Sufficient when the right action depends only on what is currently sensed.",
        ],
        "limitations": [
            "Cannot know which rooms were cleaned or when the job is finished.",
            "Can loop forever in partially observable environments; randomisation mitigates "
            "but does not remove wasted work.",
            "Cannot pursue goals or weigh trade-offs.",
        ],
        "implementation": "SimpleReflexAgent (src/aial/agents/simple_reflex.py) applies three "
        "rules. The 'fixed' movement policy demonstrates looping; the 'random' policy eventually "
        "visits every room but never stops by itself.",
        "pseudocode": "function SIMPLE-REFLEX-AGENT(percept)\n"
        "  if percept.status = Dirty then return Suck\n"
        "  if percept.open_exits not empty then return Move(choose(open_exits))\n"
        "  return Stop",
    },
    {
        "kind": "model_based",
        "title": "Model-Based Reflex Agent",
        "definition": "Maintains internal state that depends on the percept history, using a model "
        "of how the world works, and chooses actions by rules over that state.",
        "operation": "Update the state from the previous state, last action and new percept; then "
        "match condition-action rules against the state.",
        "perception": "Current room (dirt, exits, floor) plus optional adjacent or full sensing.",
        "state": "Discovered rooms, open exits, observed dirt, visit counts, movement history, "
        "backtracking trail.",
        "decision": "Rules R1-R6 over the current percept and the internal model.",
        "action_selection": "Clean, move to a dirty or unexplored neighbour, otherwise retrace the "
        "movement history; stop when no known room needs attention.",
        "example": "A robot vacuum that remembers which rooms it has already cleaned.",
        "advantages": [
            "Works under partial observability.",
            "Avoids endless revisiting and knows when everything discovered is done.",
            "Still cheap: no search towards future states.",
        ],
        "limitations": [
            "Reactive: it retraces its trail instead of planning the shortest route.",
            "The model can become stale when the world changes out of sight.",
            "Memory grows with the size of the environment.",
        ],
        "implementation": "ModelBasedReflexAgent (src/aial/agents/model_based.py) builds a "
        "WorldModel from percepts and performs a depth-first sweep with backtracking.",
        "pseudocode": "function MODEL-BASED-REFLEX-AGENT(percept)\n"
        "  state <- UPDATE-STATE(state, percept)\n"
        "  if current room dirty then return Suck\n"
        "  if a neighbour is dirty or unexplored then push(here); return Move(neighbour)\n"
        "  if no reachable room needs attention then return Stop\n"
        "  return Move(pop(trail))",
    },
    {
        "kind": "goal_based",
        "title": "Goal-Based Agent",
        "definition": "Uses goal information that describes desirable situations and chooses "
        "actions that lead towards a goal state, typically by search or planning.",
        "operation": "Update state, test the goal, plan a sequence of actions that achieves it, "
        "execute the plan and replan when it becomes invalid.",
        "perception": "Same sensors as the model-based agent.",
        "state": "World model, explicit goal, current plan and target.",
        "decision": "Goal test plus breadth-first search for the nearest room violating the goal.",
        "action_selection": "Follow the plan; suck on reaching a dirty room; stop once the goal "
        "test succeeds.",
        "example": "A delivery robot that plans a route to every address on its list.",
        "advantages": [
            "Looks ahead: acts to bring about future states.",
            "Flexible: changing the goal changes the behaviour without new rules.",
            "Shorter routes than reflexive backtracking.",
        ],
        "limitations": [
            "Success is binary; all goal states are equally good.",
            "Ignores costs it was not asked about (BFS counts moves, not energy).",
            "Planning costs computation.",
        ],
        "implementation": "GoalBasedAgent (src/aial/agents/goal_based.py) with the goal 'every "
        "accessible room explored and clean', planning with BFS over its WorldModel.",
        "pseudocode": "function GOAL-BASED-AGENT(percept)\n"
        "  state <- UPDATE-STATE(state, percept)\n"
        "  if current room dirty then return Suck\n"
        "  if GOAL-TEST(state) then return Stop\n"
        "  if plan is invalid then plan <- BFS(state, nearest room violating goal)\n"
        "  return next step of plan",
    },
    {
        "kind": "utility_based",
        "title": "Utility-Based Agent",
        "definition": "Uses a utility function that scores how desirable outcomes are and chooses "
        "the action with the highest expected utility.",
        "operation": "Update state and beliefs, score each alternative (including stopping), pick "
        "the maximum and act on it.",
        "perception": "Same sensors, plus battery and energy used.",
        "state": "World model, dirt probability estimate, exploration rate, weights.",
        "decision": "Expected utility U = w_clean*C - w_remaining*(X - C) - w_movement*M "
        "- w_energy*E - w_distance*D - w_time*T, where C is the expected dirt gained and X all "
        "expected dirt still pending; stopping scores -w_remaining*X.",
        "action_selection": "Move towards the best room, clean it, or stop when no option beats "
        "stopping.",
        "example": "A vacuum that skips a distant, probably-clean room to save battery.",
        "advantages": [
            "Trades off conflicting objectives explicitly.",
            "Handles uncertainty through expected values.",
            "Behaviour can be tuned by changing documented weights.",
        ],
        "limitations": [
            "Results depend on the designed utility function and weights.",
            "One-target lookahead is not a globally optimal tour.",
            "Poor probability estimates early in a run can mislead it.",
        ],
        "implementation": "UtilityBasedAgent (src/aial/agents/utility_based.py) evaluates every "
        "reachable pending room with cheapest-route costs and a Laplace dirt estimate.",
        "pseudocode": "function UTILITY-BASED-AGENT(percept)\n"
        "  state <- UPDATE-STATE(state, percept)\n"
        "  if current room dirty then return Suck            # dominates alternatives\n"
        "  X <- expected dirt units in all pending rooms\n"
        "  for room in pending rooms: score[room] <- U(room)  # penalises X - C left\n"
        "  score[Stop] <- -w_remaining * X\n"
        "  return first step towards argmax(score)",
    },
    {
        "kind": "learning",
        "title": "Learning Agent",
        "definition": "An agent that improves its performance from experience. It combines a "
        "performance element, a learning element, a critic and a problem generator.",
        "operation": "Act, receive a reward from the critic, update the learned knowledge and "
        "occasionally explore.",
        "perception": "Same sensors; percepts are encoded into a state.",
        "state": "World model for state construction; a table of action values Q(s, a).",
        "decision": "Greedy choice over learned Q-values (epsilon-greedy while training).",
        "action_selection": "UP, RIGHT, DOWN, LEFT or SUCK with the highest Q(s, a). STOP is "
        "not learned: a goal test on the agent's own map ends the run.",
        "example": "A robot that learns, from rewards, to clean dirt and avoid walls.",
        "advantages": [
            "Behaviour is learned from reward instead of being hand-coded.",
            "Can reach optimal behaviour when the state captures what matters.",
            "Adapts to the reward signal it is given.",
        ],
        "limitations": [
            "Needs many training episodes before it is useful.",
            "Tables do not scale to large state spaces; exact-state tables do not transfer "
            "to other buildings.",
            "Results depend heavily on reward and state design.",
        ],
        "implementation": "LearningAgent (src/aial/agents/learning_agent.py) with tabular "
        "Q-learning (src/aial/learning). Two state representations: exact layout state, and "
        "transferable local features that include one hand-designed feature (the direction of "
        "the nearest unfinished room on the agent's map).",
        "pseudocode": "for each episode: s <- initial state\n"
        "  repeat: a <- epsilon-greedy(Q, s)\n"
        "          r, s' <- environment(a)\n"
        "          Q(s,a) <- Q(s,a) + alpha*(r + gamma*max_a' Q(s',a') - Q(s,a))\n"
        "          s <- s'\n"
        "  until goal or step limit",
    },
]

ALGORITHM_THEORY: list[dict] = [
    {
        "key": "bfs",
        "title": "Breadth-First Search (BFS)",
        "strategy": "Expand the shallowest node first, level by level.",
        "frontier": "FIFO queue",
        "complete": "Yes (finite branching)",
        "optimal": "Only when all step costs are equal (fewest connections)",
        "time": "O(V + E); O(b^d) in tree terms",
        "space": "O(V); O(b^d)",
        "use_when": "Unweighted graphs where the fewest steps matter.",
        "pseudocode": "frontier <- queue([start]); reached <- {start}\n"
        "while frontier not empty:\n"
        "  n <- frontier.pop_front()\n"
        "  for m in neighbours(n):\n"
        "    if m not in reached:\n"
        "      parent[m] <- n; if m = goal: return path(m)\n"
        "      reached.add(m); frontier.push_back(m)\n"
        "return failure",
    },
    {
        "key": "dfs",
        "title": "Depth-First Search (DFS)",
        "strategy": "Follow one branch as deep as possible before backtracking.",
        "frontier": "LIFO stack",
        "complete": "Yes on finite graphs with a visited set",
        "optimal": "No",
        "time": "O(V + E); O(b^m)",
        "space": "O(V) with a visited set; O(bm) for tree search",
        "use_when": "Memory is tight or any path will do (e.g. exploring a maze).",
        "pseudocode": "stack <- [(start, none)]; visited <- {}\n"
        "while stack not empty:\n"
        "  n, p <- stack.pop(); if n in visited: continue\n"
        "  visited.add(n); parent[n] <- p\n"
        "  if n = goal: return path(n)\n"
        "  push unvisited neighbours of n (reverse alphabetical order)\n"
        "return failure",
    },
    {
        "key": "ucs",
        "title": "Uniform-Cost Search (UCS)",
        "strategy": "Expand the node with the lowest path cost g(n) (Dijkstra's idea).",
        "frontier": "Priority queue ordered by g",
        "complete": "Yes (finite graph, non-negative costs)",
        "optimal": "Yes, with non-negative step costs",
        "time": "O((V + E) log V)",
        "space": "O(V + E)",
        "use_when": "Step costs differ and no good heuristic exists.",
        "pseudocode": "frontier <- priority queue by g; g[start] <- 0\n"
        "while frontier not empty:\n"
        "  n <- pop lowest g (skip stale entries); if n = goal: return path(n)\n"
        "  for m in neighbours(n):\n"
        "    if g[n] + c(n,m) < g[m]:\n"
        "      g[m] <- g[n] + c(n,m); parent[m] <- n; push m with g[m]\n"
        "return failure",
    },
    {
        "key": "astar",
        "title": "A* Search",
        "strategy": "Expand the node with the lowest f(n) = g(n) + h(n).",
        "frontier": "Priority queue ordered by f (ties: smaller h)",
        "complete": "Yes (finite graph, non-negative costs)",
        "optimal": "Yes, when h is admissible (with re-opening)",
        "time": "Depends on heuristic accuracy; exponential in the worst case",
        "space": "O(V + E) here; all generated nodes are kept",
        "use_when": "Step costs differ and an admissible estimate of remaining cost exists.",
        "pseudocode": "frontier <- priority queue by g + h; g[start] <- 0\n"
        "while frontier not empty:\n"
        "  n <- pop lowest f (skip stale entries); if n = goal: return path(n)\n"
        "  for m in neighbours(n):\n"
        "    if g[n] + c(n,m) < g[m]:          # re-open if cheaper\n"
        "      g[m] <- g[n] + c(n,m); parent[m] <- n; push m with g[m] + h(m)\n"
        "return failure",
    },
]

Q_LEARNING: dict[str, str] = {
    "update": "Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]",
    "alpha": "Learning rate: how strongly new experience overrides the old estimate.",
    "gamma": "Discount factor: how much future reward matters relative to immediate reward.",
    "epsilon": "Exploration rate: probability of a random action instead of the greedy one.",
    "convergence": "Watkins and Dayan (1992) prove convergence to the optimal action values when "
    "every state-action pair is tried infinitely often and the learning rates satisfy the usual "
    "stochastic-approximation conditions. AIAL uses a constant alpha and a finite number of "
    "episodes, so the theorem is not strictly satisfied; results are therefore verified "
    "empirically against computed optimal benchmarks.",
    "limitations": "Tabular Q-learning stores one value per state-action pair, so it cannot scale "
    "to large state spaces without abstraction; it learns nothing about states it never visits; "
    "and it optimises exactly the reward it is given.",
}

REFERENCES: list[str] = [
    "Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. Numerische "
    "Mathematik, 1(1), 269-271. https://doi.org/10.1007/BF01386390",
    "Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, "
    "and function using NetworkX. In Proceedings of the 7th Python in Science Conference "
    "(pp. 11-15).",
    "Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with "
    "NumPy. Nature, 585, 357-362. https://doi.org/10.1038/s41586-020-2649-2",
    "Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic "
    "determination of minimum cost paths. IEEE Transactions on Systems Science and Cybernetics, "
    "4(2), 100-107. https://doi.org/10.1109/TSSC.1968.300136",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in "
    "Python. Journal of Machine Learning Research, 12, 2825-2830.",
    "Russell, S. J., & Norvig, P. (2021). Artificial intelligence: A modern approach (4th ed.). "
    "Pearson.",
    "Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction (2nd ed.). "
    "MIT Press.",
    "Tarjan, R. (1972). Depth-first search and linear graph algorithms. SIAM Journal on Computing, "
    "1(2), 146-160. https://doi.org/10.1137/0201010",
    "Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8(3-4), 279-292. "
    "https://doi.org/10.1007/BF00992698",
]
