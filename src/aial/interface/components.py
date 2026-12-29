"""Reusable Streamlit components, most importantly the explainability panel."""

from __future__ import annotations

import html
from collections.abc import Sequence

import pandas as pd
import streamlit as st

from aial.core.decision import Decision
from aial.navigation.navigator import NavigationStep
from aial.vacuum.simulation import Metrics, StepRecord

PLOTLY_CONFIG = {"displayModeBar": False, "scrollZoom": False}

CSS = """
<style>
.aial-explain {display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:8px;}
.aial-explain div {background:#F6F7FB; border-left:4px solid #3D4DB7; border-radius:6px;
  padding:8px 12px; font-size:0.92rem; line-height:1.35;}
.aial-explain b {display:block; font-size:0.72rem; letter-spacing:0.06em; color:#3D4DB7;
  text-transform:uppercase; margin-bottom:2px;}
.aial-legend {display:flex; flex-wrap:wrap; gap:14px; font-size:0.82rem; color:#455A64;
  margin:-4px 0 6px 2px;}
.aial-legend span {display:inline-flex; align-items:center; gap:5px;}
.aial-legend i {width:13px; height:13px; border-radius:3px; border:1px solid #90A4AE;
  display:inline-block;}
.aial-card {border:1px solid #E0E3EF; border-radius:10px; padding:14px 16px; height:100%;}
.aial-card h4 {margin:0 0 6px 0; font-size:1rem;}
.aial-card p {margin:0; font-size:0.9rem; color:#455A64;}
.block-container {padding-top: 2.2rem;}
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def explanation_panel(items: Sequence[tuple[str, str]]) -> None:
    cells = "".join(
        f"<div><b>{html.escape(label)}</b>{html.escape(text)}</div>" for label, text in items
    )
    st.html(f'<div class="aial-explain">{cells}</div>')


def decision_items(record: StepRecord) -> list[tuple[str, str]]:
    decision: Decision = record.decision
    return [
        ("1. What it observed", decision.observation),
        ("2. What it knows", decision.knowledge),
        ("3. Its objective", decision.objective),
        ("4. Available actions", ", ".join(a.value for a in decision.available_actions)),
        ("5. Action chosen", f"{decision.action.value} — {decision.rule}"),
        ("6. Why", decision.reason),
        ("7. Outcome", record.result.message),
        ("8. What it considers next", decision.next_consideration),
    ]


def navigation_items(step: NavigationStep) -> list[tuple[str, str]]:
    return [
        ("1. What it observed", step.observation),
        ("2. What it knows", step.knowledge),
        ("3. Its objective", step.objective),
        ("4. Available actions", ", ".join(step.available)),
        ("5. Action chosen", step.selected),
        ("6. Why", step.reason),
        ("7. Outcome", step.outcome),
        ("8. What it considers next", step.next_consideration),
    ]


def candidates_table(decision: Decision) -> None:
    if not decision.candidates:
        return
    rows = [
        {
            "Chosen": "✓" if c.selected else "",
            "Alternative / rule": c.label,
            "Score": c.score,
            "Detail": c.detail,
        }
        for c in decision.candidates
    ]
    frame = pd.DataFrame(rows)
    if frame["Score"].isna().all():
        frame = frame.drop(columns="Score")
    if (frame["Detail"] == "").all():
        frame = frame.drop(columns="Detail")
    st.dataframe(frame, hide_index=True, width="stretch")


def legend(entries: Sequence[tuple[str, str]]) -> None:
    chips = "".join(
        f'<span><i style="background:{color}"></i>{html.escape(label)}</span>'
        for color, label in entries
    )
    st.html(f'<div class="aial-legend">{chips}</div>')


def metrics_row(metrics: Metrics) -> None:
    columns = st.columns(6)
    columns[0].metric(
        "Cleaned",
        metrics.rooms_cleaned,
        help="Rooms whose dirt was completely removed.",
    )
    columns[1].metric("Dirty rooms left", metrics.remaining_dirty_rooms)
    columns[2].metric("Actions", metrics.steps)
    columns[3].metric("Energy used", f"{metrics.energy:g}")
    columns[4].metric("Moves", metrics.movements, help=f"{metrics.bumps} bump(s)")
    columns[5].metric("Coverage", f"{100 * metrics.coverage:.0f}%")


def card(title: str, body: str) -> None:
    st.html(f'<div class="aial-card"><h4>{html.escape(title)}</h4><p>{html.escape(body)}</p></div>')
