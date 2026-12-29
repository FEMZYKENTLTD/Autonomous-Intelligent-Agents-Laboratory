"""Graphviz (DOT) diagrams of the agent architectures and algorithms.

Used by the application and rendered to images for the practical report, so both
show the same design.
"""

from __future__ import annotations

_STYLE = """
  graph [rankdir=LR, bgcolor="transparent", nodesep=0.35, ranksep=0.45];
  node [shape=box, style="rounded,filled", fillcolor="#EEF0FB", color="#3D4DB7",
        fontname="Helvetica", fontsize=11, margin="0.12,0.07"];
  edge [color="#546E7A", fontname="Helvetica", fontsize=9];
  env [label="Environment", fillcolor="#E8F5E9", color="#2E7D32"];
"""


def _digraph(body: str, style: str = _STYLE) -> str:
    return "digraph G {" + style + body + "}\n"


AGENT_DIAGRAMS: dict[str, str] = {
    "simple_reflex": _digraph(
        """
  sensors [label="Sensors"]; percept [label="What the world is\\nlike now"];
  rules [label="Condition-action\\nrules"]; act [label="Actuators"];
  env -> sensors [label="percept"]; sensors -> percept -> rules -> act;
  act -> env [label="action"];
"""
    ),
    "model_based": _digraph(
        """
  sensors [label="Sensors"]; state [label="Internal state\\n(map, visits, dirt)"];
  update [label="Update state using\\nmodel of the world"];
  rules [label="Condition-action\\nrules"]; act [label="Actuators"];
  env -> sensors [label="percept"]; sensors -> update; state -> update [dir=both];
  update -> rules -> act; act -> env [label="action"];
"""
    ),
    "goal_based": _digraph(
        """
  sensors [label="Sensors"]; state [label="Internal state"];
  goal [label="Goal: every room\\nchecked and clean", fillcolor="#FFF3E0", color="#EF6C00"];
  plan [label="Goal test and search:\\nwhat happens if I do A?"]; act [label="Actuators"];
  env -> sensors [label="percept"]; sensors -> state -> plan; goal -> plan;
  plan -> act [label="next step of plan"]; act -> env [label="action"];
"""
    ),
    "utility_based": _digraph(
        """
  sensors [label="Sensors"]; state [label="Internal state\\nand beliefs"];
  predict [label="Outcomes of each\\noption (incl. stop)"];
  utility [label="Utility function\\n(dirt, energy, distance, time)", fillcolor="#FFF3E0",
           color="#EF6C00"];
  choose [label="Highest expected\\nutility"]; act [label="Actuators"];
  env -> sensors [label="percept"]; sensors -> state -> predict -> choose; utility -> choose;
  choose -> act; act -> env [label="action"];
"""
    ),
    "learning": _digraph(
        """
  critic [label="Critic\\n(reward model)"]; learner [label="Learning element\\n(Q update)"];
  performer [label="Performance element\\n(Q-table policy)"];
  explorer [label="Problem generator\\n(exploration)"]; act [label="Actuators"];
  sensors [label="Sensors"];
  env -> sensors [label="percept"]; sensors -> performer -> act; act -> env [label="action"];
  sensors -> critic; critic -> learner [label="reward"];
  learner -> performer [label="better values"]; learner -> explorer [dir=back];
  explorer -> performer;
"""
    ),
}

LOOP_DIAGRAM = _digraph(
    """
  perceive [label="1. Perceive"]; update [label="2. Update\\nknowledge"];
  decide [label="3. Decide"]; act [label="4. Act"];
  measure [label="Performance\\nmeasure", fillcolor="#FFF3E0", color="#EF6C00"];
  env -> perceive [label="percept"]; perceive -> update -> decide -> act;
  act -> env [label="action"]; env -> measure [style=dashed];
  act -> perceive [label="feedback", style=dashed];
"""
)

_FLOW_STYLE = """
  graph [rankdir=TB, bgcolor="transparent", nodesep=0.3, ranksep=0.3];
  node [shape=box, style="rounded,filled", fillcolor="#EEF0FB", color="#3D4DB7",
        fontname="Helvetica", fontsize=11];
  edge [color="#546E7A", fontname="Helvetica", fontsize=9];
"""

VACUUM_DECISION_FLOW = _digraph(
    """
  percept [label="Sense current room"];
  dirty [label="Dirty?", shape=diamond];
  suck [label="SUCK"];
  left [label="Anything left\\nto clean or explore?", shape=diamond];
  stop [label="STOP"];
  move [label="Choose a move\\n(architecture decides how)"];
  percept -> dirty; dirty -> suck [label="yes"]; dirty -> left [label="no"];
  left -> stop [label="no"]; left -> move [label="yes"];
  suck -> percept; move -> percept;
""",
    _FLOW_STYLE,
)

QLEARNING_FLOW = _digraph(
    """
  init [label="Q(s,a) = 0"]; start [label="Start episode\\n(random dirt / building)"];
  choose [label="Choose a: epsilon-greedy"]; step [label="Act; observe r, s'"];
  update [label="Q(s,a) += alpha [r + gamma max Q(s',.) - Q(s,a)]"];
  done [label="Goal or step limit?", shape=diamond]; more [label="More episodes?", shape=diamond];
  end [label="Greedy policy"];
  init -> start -> choose -> step -> update -> done;
  done -> choose [label="no"]; done -> more [label="yes"]; more -> start [label="yes"];
  more -> end [label="no"];
""",
    _FLOW_STYLE,
)

SEARCH_FLOW = _digraph(
    """
  init [label="frontier = {start}"]; empty [label="Frontier empty?", shape=diamond];
  fail [label="No route"]; pick [label="Remove next node\\n(FIFO / LIFO / lowest g or f)"];
  goal [label="Goal?", shape=diamond]; done [label="Return route"];
  expand [label="Add successors\\n(not reached, or cheaper)"];
  init -> empty; empty -> fail [label="yes"]; empty -> pick [label="no"]; pick -> goal;
  goal -> done [label="yes"]; goal -> expand [label="no"]; expand -> empty;
  expand -> done [label="BFS only:\\na successor\\nis the goal", style=dashed];
""",
    _FLOW_STYLE,
)
