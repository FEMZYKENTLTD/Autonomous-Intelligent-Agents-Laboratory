"""Application entry point: page configuration and navigation."""

from __future__ import annotations

import streamlit as st

from aial import __version__
from aial.interface import components
from aial.interface.links import PAGES
from aial.interface.pages_registry import build_pages


def main() -> None:
    st.set_page_config(
        page_title="AIAL · Autonomous Intelligent Agents Laboratory",
        page_icon=":material/smart_toy:",
        layout="wide",
    )
    components.inject_css()
    build_pages()
    current = st.navigation(
        {
            "Laboratory": [PAGES["home"], PAGES["architectures"]],
            "Experiments": [
                PAGES["vacuum"],
                PAGES["destination"],
                PAGES["comparison"],
                PAGES["learning"],
                PAGES["analytics"],
            ],
            "Reference": [PAGES["education"], PAGES["documentation"], PAGES["about"]],
        }
    )
    st.sidebar.caption(f"AIAL {__version__} · CSE 437 practical")
    current.run()


if __name__ == "__main__":
    main()
