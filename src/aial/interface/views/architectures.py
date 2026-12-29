"""The five agent architectures: theory, implementation and live demonstration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from aial.agents.registry import create_agent
from aial.content.diagrams import AGENT_DIAGRAMS
from aial.content.theory import AGENT_THEORY
from aial.environments.scenarios import PRESETS, preset
from aial.interface import state
from aial.interface.replay import replay_viewer

COMPARISON = [
    # (property, reflex, model-based, goal-based, utility-based, learning)
    ("Uses percept history", "No", "Yes", "Yes", "Yes", "Yes (via state)"),
    ("Internal model", "None", "Map + memory", "Map + memory", "Map + beliefs", "Map → state"),
    ("Looks ahead", "No", "No", "Plans routes", "Scores targets", "Learned values"),
    ("Explicit goal / utility", "No", "No", "Goal", "Utility", "Reward"),
    ("Knows when finished", "No", "Yes", "Yes", "Yes (or gives up)", "Yes (goal test)"),
    ("Improves with experience", "No", "No", "No", "No", "Yes (training)"),
]
DEMO_BUILDINGS = ("classic", "studio", "apartment", "maze", "office")


def _demonstration(kind: str) -> None:
    st.markdown("#### Demonstration")
    columns = st.columns([2, 1])
    building = columns[0].selectbox(
        "Building",
        DEMO_BUILDINGS,
        index=1 if kind == "learning" else 0 if kind == "simple_reflex" else 2,
        format_func=lambda k: PRESETS[k]().name,
        key=f"demo_building_{kind}",
    )
    scenario = preset(building)
    policy = None
    reflex_policy = "random"
    if kind == "simple_reflex":
        reflex_policy = columns[1].radio(
            "Movement", ["random", "fixed"], horizontal=True, key="demo_reflex"
        )
    if kind == "learning":
        policy = state.local_policy(scenario.sensor)
        columns[1].caption("Uses a Q-table trained on random buildings (local features).")
    if not st.toggle("Run the demonstration", key=f"demo_on_{kind}"):
        return
    replay_viewer(
        scenario,
        lambda: create_agent(
            kind, labeler=scenario.layout.label, reflex_policy=reflex_policy, policy=policy
        ),
        key=f"demo_{kind}_{building}_{reflex_policy}",
        max_steps=200 if kind == "simple_reflex" else 500,
    )


def render() -> None:
    st.title("Intelligent Agent Architectures")
    st.caption(
        "An agent perceives its environment and acts on it. The five architectures differ in what "
        "they remember and how they choose."
    )
    header = ["Property", "Simple reflex", "Model-based", "Goal-based", "Utility-based", "Learning"]
    st.dataframe(pd.DataFrame(COMPARISON, columns=header), hide_index=True, width="stretch")

    tabs = st.tabs([t["title"] for t in AGENT_THEORY])
    for tab, theory in zip(tabs, AGENT_THEORY):
        kind = theory["kind"]
        with tab:
            st.markdown(f"**Definition.** {theory['definition']}")
            st.markdown(f"**How it operates.** {theory['operation']}")
            st.graphviz_chart(AGENT_DIAGRAMS[kind], width="stretch")
            left, right = st.columns(2, gap="large")
            with left:
                st.markdown(
                    f"""
| Aspect | In this architecture |
|---|---|
| **Perception** | {theory['perception']} |
| **Internal state** | {theory['state']} |
| **Decision making** | {theory['decision']} |
| **Action selection** | {theory['action_selection']} |
| **Everyday example** | {theory['example']} |
"""
                )
            with right:
                st.markdown("**Agent program (pseudocode)**")
                st.code(theory["pseudocode"], language="text", wrap_lines=True)
            good, bad = st.columns(2)
            good.markdown("**Advantages**\n" + "".join(f"\n- {a}" for a in theory["advantages"]))
            bad.markdown("**Limitations**\n" + "".join(f"\n- {a}" for a in theory["limitations"]))
            st.info(f"**In AIAL:** {theory['implementation']}", icon=":material/code:")
            _demonstration(kind)
