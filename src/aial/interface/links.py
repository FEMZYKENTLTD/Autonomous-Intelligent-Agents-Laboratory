"""Page objects registered by the application, so views can link to each other."""

from __future__ import annotations

import streamlit as st

PAGES: dict[str, object] = {}


def page_link(key: str, label: str, container=st) -> None:
    """Link to a page; show plain text when a view runs without navigation (tests)."""
    target = PAGES.get(key)
    if target is None:
        container.caption(label)
    else:
        container.page_link(target, label=label)
