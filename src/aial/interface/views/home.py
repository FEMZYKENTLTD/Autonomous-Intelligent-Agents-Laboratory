"""Landing page."""

from __future__ import annotations

import streamlit as st

from aial import PROJECT_TITLE
from aial.content.diagrams import LOOP_DIAGRAM
from aial.content.theory import AGENT_THEORY
from aial.interface import components
from aial.interface.links import page_link

DESCRIPTION = (
    "An interactive artificial intelligence laboratory for designing, simulating and evaluating "
    "autonomous intelligent agents through environmental perception, decision-making, "
    "vacuum-cleaning automation, goal-directed navigation, reinforcement learning and intelligent "
    "search algorithms."
)


def render() -> None:
    st.title(PROJECT_TITLE)
    st.markdown(f"##### {DESCRIPTION}")
    st.caption(
        "CSE 437 practical · Aim: to develop an intelligent agent capable of observing its "
        "environment and selecting appropriate actions."
    )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Exercise 1 · Vacuum cleaner agent")
        st.write(
            "Identify whether a room is dirty or clean and select an appropriate action, with five "
            "agent architectures on configurable multi-room buildings."
        )
        page_link("vacuum", "Open the vacuum simulation")
    with right, st.container(border=True):
        st.subheader("Exercise 2 · Destination search agent")
        st.write(
            "Search for a destination in a small environment with BFS, DFS, UCS and A*, move "
            "there, sense blocked paths and replan."
        )
        page_link("destination", "Open destination search")

    st.subheader("Five agent architectures")
    columns = st.columns(5)
    summaries = {
        "simple_reflex": "Rules on the current percept only.",
        "model_based": "Remembers what it has seen; rules over that state.",
        "goal_based": "Plans towards an explicit goal and tests it.",
        "utility_based": "Scores every option and takes the best trade-off.",
        "learning": "Learns action values from rewards (Q-learning).",
    }
    for column, theory in zip(columns, AGENT_THEORY):
        with column:
            components.card(theory["title"], summaries[theory["kind"]])
    page_link("architectures", "Study and demonstrate the architectures")

    st.subheader("The perceive–decide–act cycle")
    st.graphviz_chart(LOOP_DIAGRAM, width="stretch")
    st.markdown(
        "Every action in AIAL is explained from the variables the agent actually used: what it "
        "observed, what it knows, its objective, the available actions, the chosen action, why, "
        "the outcome and what it considers next."
    )
    columns = st.columns(4)
    links = [
        ("comparison", "Compare search algorithms"),
        ("learning", "Train a learning agent"),
        ("analytics", "Measure agents at scale"),
        ("education", "Read the theory"),
    ]
    for column, (key, label) in zip(columns, links):
        page_link(key, label, column)
