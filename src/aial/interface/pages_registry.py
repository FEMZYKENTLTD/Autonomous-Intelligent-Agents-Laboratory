"""The page objects, shared so that pages can link to each other."""

from __future__ import annotations

import streamlit as st

from aial.interface.links import PAGES
from aial.interface.views import (
    about,
    analytics,
    architectures,
    comparison,
    destination,
    documentation,
    education,
    home,
    learning,
    vacuum,
)

PAGE_SPECS: dict[str, tuple] = {
    # key: (render function, title, icon, url path)
    "home": (home.render, "Home", ":material/home:", "home"),
    "architectures": (
        architectures.render,
        "Intelligent Agent Architectures",
        ":material/account_tree:",
        "architectures",
    ),
    "vacuum": (vacuum.render, "Vacuum Cleaner Simulation", ":material/cleaning_services:", "vacuum"),
    "destination": (destination.render, "Destination Search", ":material/route:", "destination"),
    "comparison": (
        comparison.render,
        "Search Algorithm Comparison",
        ":material/compare_arrows:",
        "comparison",
    ),
    "learning": (learning.render, "Learning Agent Laboratory", ":material/school:", "learning"),
    "analytics": (
        analytics.render,
        "Agent Performance Analytics",
        ":material/monitoring:",
        "analytics",
    ),
    "education": (education.render, "Educational Resources", ":material/menu_book:", "education"),
    "documentation": (
        documentation.render,
        "Project Documentation",
        ":material/description:",
        "documentation",
    ),
    "about": (about.render, "About AIAL", ":material/info:", "about"),
}

def build_pages() -> None:
    """Create fresh page objects (Streamlit requires this on every rerun)."""
    PAGES.clear()
    for key, (render, title, icon, path) in PAGE_SPECS.items():
        PAGES[key] = st.Page(render, title=title, icon=icon, url_path=path, default=key == "home")
