"""About the laboratory."""

from __future__ import annotations

import platform
from importlib.metadata import PackageNotFoundError, version

import pandas as pd
import streamlit as st

from aial import COURSE_CODE, PROJECT_TITLE, __version__

REPOSITORY = "https://github.com/FEMZYKENTLTD/Autonomous-Intelligent-Agents-Laboratory"
PACKAGES = (
    "streamlit",
    "plotly",
    "networkx",
    "numpy",
    "pandas",
    "scikit-learn",
    "pytest",
)


def installed_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def render() -> None:
    st.title("About AIAL")
    st.markdown(
        f"""
**{PROJECT_TITLE}** (AIAL) {__version__} is a {COURSE_CODE} practical: a laboratory for building,
running and comparing intelligent agents.

- **Exercise 1:** a vacuum-cleaner agent that identifies dirty and clean rooms and selects actions.
- **Exercise 2:** an agent that searches for a destination in a small environment.
- **Five architectures:** simple reflex, model-based reflex, goal-based, utility-based, learning.

Source code: [{REPOSITORY}]({REPOSITORY}) · Licence: MIT.
"""
    )
    st.subheader("Principles")
    st.markdown(
        """
- Agents only see percepts; the environment measures performance.
- Explanations are produced from the variables each agent used to decide.
- Results shown in the app are computed live; nothing is pre-recorded.
- Optimality is claimed only under the conditions that guarantee it.
"""
    )
    st.subheader("Running on")
    rows = [("Python", platform.python_version())]
    rows += [(name, installed_version(name)) for name in PACKAGES]
    st.dataframe(pd.DataFrame(rows, columns=["Component", "Version"]), hide_index=True, width=360)
    st.caption(
        "The Romania road map follows the classic example in Russell and Norvig's textbook; the "
        "campus map and vacuum buildings are fictional."
    )
