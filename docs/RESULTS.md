# Experimental results

All numbers come from `python scripts/reproduce_results.py`, which fixes every random seed, so running it again reproduces this file exactly. Timings are deliberately left out because they depend on the machine. Actions are counted as in the simulator: every move and every SUCK costs one action; STOP is not counted.

## 1. Vacuum cleaner: the five preset buildings

Actions / energy until every accessible room is clean:

| Building | Reflex | Model | Goal | Utility | Learning |
| --- | --- | --- | --- | --- | --- |
| Classic two-room world | 3 / 5 | 3 / 5 | 3 / 5 | 3 / 5 | 3 / 5 |
| Studio flat (3x3) | 19 / 23 | 9 / 13 | 9 / 13 | 9 / 13 | 9 / 13 |
| Apartment (4x6) | 68 / 88 | 45 / 64 | 35 / 50 | 34 / 48 | 35 / 50 |
| Office floor (6x8) | 406 / 536 | 62 / 89 | 54 / 77 | 51 / 69 | 62 / 88 |
| Corridor maze (5x5) | 191 / 196 | 27 / 32 | 27 / 32 | 29 / 34 | 27 / 32 |

Actions / energy for the whole run:

| Building | Reflex | Model | Goal | Utility | Learning |
| --- | --- | --- | --- | --- | --- |
| Classic two-room world | 500 / 502 | 3 / 5 | 3 / 5 | 3 / 5 | 3 / 5 |
| Studio flat (3x3) | 500 / 566 | 10 / 14 | 10 / 14 | 10 / 14 | 10 / 14 |
| Apartment (4x6) | 500 / 632 | 45 / 64 | 35 / 50 | 37 / 52 | 35 / 50 |
| Office floor (6x8) | 500 / 630 | 63 / 90 | 55 / 78 | 55 / 76 | 63 / 89 |
| Corridor maze (5x5) | 500 / 505 | 27 / 32 | 27 / 32 | 29 / 34 | 27 / 32 |

The simple reflex agent cannot tell when the job is finished, so it keeps acting until the 500-action step limit. The other four stop by themselves; their whole-run totals can exceed the until-clean figures because they must still check unexplored rooms before they know the building is clean. The office floor has 36/38 accessible rooms (two are walled in).

## 2. Vacuum cleaner: 100 random buildings

Sizes 4×4, 5×5, 4×6 and 6×6, 20 % obstacles, 40 % dirty rooms, local sensors, step limit 500 (seeds 500,000 upwards, never used for training). *Until clean* averages are over completed runs only.

| Agent | Runs | Completion % | Declared done % | Actions until clean | Energy until clean | Actions (total) | Energy (total) | Wasted sucks | Coverage % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Simple Reflex Agent | 100 | 96 | 0 | 158.3 | 181.1 | 500 | 555.4 | 0 | 99.4 |
| Model-Based Reflex Agent | 100 | 100 | 100 | 32.8 | 43.3 | 37 | 47.9 | 0 | 100 |
| Goal-Based Agent | 100 | 100 | 100 | 30.3 | 40.5 | 33.2 | 43.7 | 0 | 100 |
| Utility-Based Agent | 100 | 100 | 100 | 30.6 | 40.8 | 33.5 | 43.9 | 0 | 100 |
| Learning Agent (Q-learning) | 100 | 100 | 100 | 31.3 | 41.6 | 34.7 | 45.4 | 0 | 100 |

## 3. Utility weight profiles

The same buildings, utility-based agent only. *Energy saver* deliberately leaves dirt behind when fetching it costs more than it is worth.

| Weights | Completion % | Actions (total) | Energy (total) | Dirt removed |
| --- | --- | --- | --- | --- |
| Balanced | 100 | 33.5 | 43.9 | 8.09 |
| Thorough | 100 | 33.5 | 43.9 | 8.09 |
| Energy saver | 32 | 20.2 | 27.2 | 5.66 |

## 4. Battery-limited cleaning

100 buildings with up to 3 units of dirt per room (seeds 600,000 upwards). The battery ends the run; the table shows the mean number of dirt units removed. With *full* sensors an agent sees all dirt in the building.

| Sensors | Battery | Reflex | Model | Goal | Learning | Utility (Balanced) | Utility (Thorough) | Utility (Energy saver) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| local | 20 | 4.42 | 5.79 | 5.81 | 5.4 | 5.77 | 5.77 | 5.56 |
| local | 30 | 5.98 | 8.19 | 8.27 | 8.02 | 8.25 | 8.25 | 7.79 |
| local | 45 | 7.81 | 11.32 | 11.59 | 11.34 | 11.49 | 11.49 | 10.45 |
| full | 20 | 4.42 | 6.09 | 6.66 | 6.54 | 6.81 | 6.81 | 6.74 |
| full | 30 | 5.98 | 8.5 | 9.41 | 9.34 | 9.56 | 9.56 | 9.29 |
| full | 45 | 7.81 | 11.25 | 12.71 | 12.65 | 12.63 | 12.63 | 11.73 |

The utility-based agent does not dominate the goal-based agent: its advantage appears only when it can see where the dirt is and energy is scarce.

## 5. Destination search: two single problems

**University campus: Main Gate → Innovation Hub**

| Algorithm | Found | Route | Moves | Cost | Cost / optimal | Expanded | Generated | Max frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Breadth-First Search | yes | Main Gate → Sports Complex → Innovation Hub | 2 | 920 | 1.305 | 4 | 10 | 5 |
| Depth-First Search | yes | Main Gate → Admin Block → Cafeteria → Chapel → Student Union → Hostel → Sports Complex → Health Centre → Computer Lab → Engineering → Innovation Hub | 10 | 1380 | 1.957 | 10 | 21 | 11 |
| Uniform-Cost Search | yes | Main Gate → Admin Block → Library → Computer Lab → Engineering → Innovation Hub | 5 | 705 | 1 | 13 | 17 | 6 |
| A* Search | yes | Main Gate → Admin Block → Library → Computer Lab → Engineering → Innovation Hub | 5 | 705 | 1 | 5 | 12 | 7 |

**Romania road map: Arad → Bucharest**

| Algorithm | Found | Route | Moves | Cost | Cost / optimal | Expanded | Generated | Max frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Breadth-First Search | yes | Arad → Sibiu → Fagaras → Bucharest | 3 | 450 | 1.077 | 5 | 9 | 5 |
| Depth-First Search | yes | Arad → Sibiu → Fagaras → Bucharest | 3 | 450 | 1.077 | 3 | 8 | 5 |
| Uniform-Cost Search | yes | Arad → Sibiu → Rimnicu Vilcea → Pitesti → Bucharest | 4 | 418 | 1 | 12 | 14 | 4 |
| A* Search | yes | Arad → Sibiu → Rimnicu Vilcea → Pitesti → Bucharest | 4 | 418 | 1 | 5 | 11 | 6 |

## 6. Destination search: every start-destination pair

*Cheapest route %* is the share of problems where the algorithm found a route as cheap as the optimum (computed by uniform-cost search).

**University campus**

| Algorithm | Problems | Solved % | Cheapest route % | Mean cost / optimal | Worst cost / optimal | Mean nodes expanded |
| --- | --- | --- | --- | --- | --- | --- |
| Breadth-First Search | 182 | 100 | 66.5 | 1.104 | 2.182 | 4.28 |
| Depth-First Search | 182 | 100 | 14.8 | 3.16 | 13.138 | 7 |
| Uniform-Cost Search | 182 | 100 | 100 | 1 | 1 | 7 |
| A* Search | 182 | 100 | 100 | 1 | 1 | 2.96 |

**Romania road map**

| Algorithm | Problems | Solved % | Cheapest route % | Mean cost / optimal | Worst cost / optimal | Mean nodes expanded |
| --- | --- | --- | --- | --- | --- | --- |
| Breadth-First Search | 380 | 100 | 71.1 | 1.038 | 1.993 | 7.65 |
| Depth-First Search | 380 | 100 | 35.3 | 2.127 | 15.9 | 10 |
| Uniform-Cost Search | 380 | 100 | 100 | 1 | 1 | 10 |
| A* Search | 380 | 100 | 100 | 1 | 1 | 5.78 |

**Teaching graph**

| Algorithm | Problems | Solved % | Cheapest route % | Mean cost / optimal | Worst cost / optimal | Mean nodes expanded |
| --- | --- | --- | --- | --- | --- | --- |
| Breadth-First Search | 72 | 100 | 87.5 | 1.058 | 2.167 | 3.14 |
| Depth-First Search | 72 | 100 | 36.1 | 2.7 | 9.5 | 4.5 |
| Uniform-Cost Search | 72 | 100 | 100 | 1 | 1 | 4.5 |
| A* Search | 72 | 100 | 100 | 1 | 1 | 2.72 |

**Romania road map (unit costs)**

| Algorithm | Problems | Solved % | Cheapest route % | Mean cost / optimal | Worst cost / optimal | Mean nodes expanded |
| --- | --- | --- | --- | --- | --- | --- |
| Breadth-First Search | 380 | 100 | 100 | 1 | 1 | 7.65 |
| Depth-First Search | 380 | 100 | 55.8 | 1.923 | 10 | 10 |
| Uniform-Cost Search | 380 | 100 | 100 | 1 | 1 | 10 |
| A* Search | 380 | 100 | 100 | 1 | 1 | 6.7 |

On weighted maps only UCS and A* (with an admissible heuristic) are always optimal. With unit costs BFS becomes optimal too. A* expands fewer nodes than UCS because the heuristic steers it towards the goal.

## 7. Blocked paths and replanning

Campus map, Main Gate → Innovation Hub, A* with the scaled straight-line heuristic. The agent discovers a blocked path only when it stands next to it, then searches again.

| Hidden blocked paths | Outcome | Distance walked (m) | Moves | Searches | Route walked |
| --- | --- | --- | --- | --- | --- |
| nothing blocked | arrived | 705 | 5 | 1 | Main Gate → Admin Block → Library → Computer Lab → Engineering → Innovation Hub |
| Computer Lab-Engineering | arrived | 830 | 6 | 2 | Main Gate → Admin Block → Library → Computer Lab → Health Centre → Science Block → Innovation Hub |
| Computer Lab-Engineering and Library-Computer Lab | arrived | 945 | 7 | 3 | Main Gate → Admin Block → Library → Lecture Theatre → Computer Lab → Health Centre → Science Block → Innovation Hub |

## 8. Vacuum Q-learning

Greedy policy (ε = 0) on held-out situations before and after training. *Goal planner* is the mean number of actions of the goal-based agent on the same situations.

**Local features** - 1,500 episodes, 209 states, 87,158 Q-updates, 40 held-out situations

| Policy | Completion % | Mean actions | Mean energy | Mean reward |
| --- | --- | --- | --- | --- |
| Before training | 2.5 | 148.7 | 190.2 | -290.2 |
| After training | 100 | 26.9 | 38 | 108.2 |

Goal planner: 26.2 actions.

**Exact state (studio)** - 4,000 episodes, 1,367 states, 107,531 Q-updates, 40 held-out situations

| Policy | Completion % | Mean actions | Mean energy | Mean reward |
| --- | --- | --- | --- | --- |
| Before training | 50 | 101.5 | 126.3 | -221.2 |
| After training | 100 | 11.2 | 16.4 | 69.2 |

Goal planner: 11.2 actions. Optimum for an agent that cannot see dirt elsewhere: 11.2 actions.

Held-out performance at intermediate checkpoints is noisy before it settles, so learning here should not be described as smooth convergence.

## 9. Route Q-learning

No map: the agent learns which connection to take from each location. Checkpoints every 25 episodes, 800 episodes in total.

| Map | Seed | Learned cost | Optimal cost (UCS) | First optimal checkpoint |
| --- | --- | --- | --- | --- |
| University campus | 0 | 705 | 705 | 25 |
| University campus | 1 | 705 | 705 | 50 |
| University campus | 2 | 705 | 705 | 25 |
| University campus | 3 | 705 | 705 | 50 |
| University campus | 4 | 705 | 705 | 50 |
| Romania road map | 0 | 418 | 418 | 25 |
| Romania road map | 1 | 418 | 418 | 25 |
| Romania road map | 2 | 418 | 418 | 25 |
| Romania road map | 3 | 418 | 418 | 25 |
| Romania road map | 4 | 418 | 418 | 25 |
| Teaching graph | 0 | 8 | 8 | 50 |
| Teaching graph | 1 | 8 | 8 | 75 |
| Teaching graph | 2 | 8 | 8 | 75 |
| Teaching graph | 3 | 8 | 8 | 50 |
| Teaching graph | 4 | 8 | 8 | 50 |

## 10. Supervised imitation of the goal-based agent

A decision tree (depth ≤ 8) trained on 150 buildings and tested on 40 others. The *guidance* feature (direction of the nearest unfinished room) is computed by path planning, so it carries part of the teacher's intelligence.

| Features | Training examples | Test accuracy % | Tree completes % | Tree mean actions | Teacher mean actions |
| --- | --- | --- | --- | --- | --- |
| with guidance | 4114 | 100 | 100 | 27.4 | 27.4 |
| local only | 4114 | 97.4 | 67.5 | 135.7 | 27.4 |
