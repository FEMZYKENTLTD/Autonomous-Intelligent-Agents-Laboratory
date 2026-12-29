"""Theory reference, kept separate from the implementation notes."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from aial.content import diagrams
from aial.content.theory import (
    AGENT_THEORY,
    ALGORITHM_THEORY,
    CONCEPTS,
    ENVIRONMENT_PROPERTIES,
    PEAS,
    Q_LEARNING,
    REFERENCES,
)


def render() -> None:
    st.title("Educational Resources")
    st.caption("Theory of intelligent agents, search and reinforcement learning.")
    concepts, environment, agents, search, learning, references = st.tabs(
        ["Core concepts", "PEAS and environment", "Agents", "Search", "Q-learning", "References"]
    )
    with concepts:
        st.table(
            pd.DataFrame(CONCEPTS, columns=["Term", "Definition", "Example in AIAL"]),
            hide_index=True,
        )
        st.markdown("**The perceive-decide-act loop**")
        st.graphviz_chart(diagrams.LOOP_DIAGRAM, width="stretch")
        st.markdown("**Vacuum decision flow (shared skeleton)**")
        st.graphviz_chart(diagrams.VACUUM_DECISION_FLOW)
    with environment:
        for task, elements in PEAS.items():
            st.markdown(f"**PEAS description - {task}**")
            st.table(
                pd.DataFrame(elements.items(), columns=["Element", "Description"]), hide_index=True
            )
        st.markdown("**Properties of the task environments**")
        st.table(
            pd.DataFrame(
                ENVIRONMENT_PROPERTIES,
                columns=["Property", "Vacuum world", "Destination search"],
            ),
            hide_index=True,
        )
    with agents:
        for theory in AGENT_THEORY:
            with st.expander(theory["title"]):
                st.markdown(f"**Definition.** {theory['definition']}")
                st.markdown(f"**Operation.** {theory['operation']}")
                st.graphviz_chart(diagrams.AGENT_DIAGRAMS[theory["kind"]], width="stretch")
                st.code(theory["pseudocode"], language="text")
                st.markdown(
                    f"**Advantages:** {' '.join(theory['advantages'])}\n\n"
                    f"**Limitations:** {' '.join(theory['limitations'])}"
                )
    with search:
        st.graphviz_chart(diagrams.SEARCH_FLOW)
        st.table(
            pd.DataFrame(
                [
                    {
                        "Algorithm": t["title"],
                        "Strategy": t["strategy"],
                        "Frontier": t["frontier"],
                        "Complete": t["complete"],
                        "Optimal": t["optimal"],
                        "Time": t["time"],
                        "Space": t["space"],
                    }
                    for t in ALGORITHM_THEORY
                ]
            ),
            hide_index=True,
        )
        st.markdown(
            "Here *V* is the number of locations, *E* the number of connections, *b* the branching "
            "factor, *d* the depth of the shallowest goal and *m* the maximum depth."
        )
        columns = st.columns(2)
        for index, theory in enumerate(ALGORITHM_THEORY):
            with columns[index % 2]:
                st.markdown(f"**{theory['title']}**")
                st.code(theory["pseudocode"], language="text")
        st.markdown(
            """
**Heuristics.** h(n) estimates the cost from n to the goal. *Admissible*: h(n) ≤ h\\*(n).
*Consistent*: h(u) ≤ c(u,v) + h(v). With an admissible heuristic A\\* returns a cheapest path
(re-opening nodes when a cheaper route is found); consistency additionally guarantees that no node
needs to be re-opened. Straight-line distance, scaled by the smallest cost per unit length, is
consistent by the triangle inequality.
"""
        )
    with learning:
        st.markdown(
            f"""
**Reinforcement learning** learns from reward: the agent is not told the correct action.

`{Q_LEARNING['update']}`

- **α** - {Q_LEARNING['alpha']}
- **γ** - {Q_LEARNING['gamma']}
- **ε** - {Q_LEARNING['epsilon']}

{Q_LEARNING['convergence']}

{Q_LEARNING['limitations']}
"""
        )
        st.graphviz_chart(diagrams.QLEARNING_FLOW)
    with references:
        for reference in REFERENCES:
            st.markdown(f"- {reference}")
