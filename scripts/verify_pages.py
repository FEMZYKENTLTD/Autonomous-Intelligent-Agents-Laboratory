#!/usr/bin/env python3
"""Check that every page of the application renders the content it is supposed to.

    pip install -r requirements-dev.txt
    CHROMIUM_PATH=/path/to/chromium CHROMIUM_ARGS="--no-sandbox ..." \
        python scripts/verify_pages.py

The script starts the application, opens each page, performs the interactions needed to reveal
the controls behind expanders and tabs, and asserts that the expected text and controls are
present. It also asserts what must *not* be there: the comparison page runs all four algorithms
and must not offer a single-algorithm choice, and the documentation page must render the
repository's images rather than fall back to a text label.

This complements ``capture_screenshots.py``: the screenshots are checked by eye, these checks are
checked by the machine.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from capture_screenshots import Browser, free_port, start_app, wait_idle  # noqa: E402

# Text that must appear on each page.
CHECKS: dict[str, list[str]] = {
    "home": [
        "Autonomous Intelligent Agents Laboratory",
        "Vacuum Cleaner Simulation",
        "Destination Search",
    ],
    "architectures": [
        "Simple Reflex Agent",
        "Model-Based Reflex Agent",
        "Goal-Based Agent",
        "Utility-Based Agent",
        "Learning Agent",
        "Run the demonstration",
    ],
    "vacuum": [
        "Vacuum Cleaner Simulation",
        "Simulation",
        "Compare all five agents",
        "Wall (thick line)",
        "Agent's internal state",
        "Action history",
        "Preset",
    ],
    "destination": [
        "Destination Search",
        "Obstacles and blocked paths",
        "Hidden blockages",
        "Algorithm",
        "A* heuristic",
        "Search trace",
        "Heuristic check",
    ],
    "comparison": [
        "Search Algorithm Comparison",
        "Nodes expanded",
        "Timing repetitions",
        "Run all-pairs benchmark",
        "BFS",
        "DFS",
        "UCS",
        "A*",
        "When is each algorithm appropriate?",
    ],
    "learning": [
        "Learning Agent Laboratory",
        "State representation",
        "Local features",
        "Exact layout state",
        "Train",
        "Learn the route",
        "Train both trees",
    ],
    "analytics": [
        "Agent Performance Analytics",
        "Five agents across many buildings",
        "Search across all pairs",
        "Solve every start–destination pair",
    ],
    "education": [
        "Educational Resources",
        "Core concepts",
        "PEAS and environment",
        "Agents",
        "Search",
        "Q-learning",
        "References",
    ],
    "documentation": [
        "Project Documentation",
        "Download the practical report (DOCX)",
        "Autonomous Intelligent Agents Laboratory",
        "Quick start",
        "Experimental results",
        "Project structure",
        "User guide",
        "Agent and algorithm design",
        "Testing",
    ],
    "about": ["About AIAL", "MIT", "CSE 437"],
}

# (kind, label) interactions to perform before reading the page text.
INTERACTIONS: dict[str, list[tuple[str, str]]] = {
    "destination": [("expander", "Obstacles and blocked paths")],
    "learning": [("tab", "Route Q-learning"), ("tab", "Supervised imitation")],
    "analytics": [("tab", "Search across all pairs")],
}

# Streamlit renders a selectbox as an input carrying the control's label.
SELECT_LABELS: dict[str, set[str]] = {
    "destination": {"Algorithm", "A* heuristic"},
}
# The comparison page runs all four algorithms, so it must not offer a single-algorithm choice.
NO_ALGORITHM_SELECT = {"comparison"}
# The documentation page displays repository images; a text label would mean one failed to load.
NO_IMAGE_FALLBACK = {"documentation"}

_SELECTORS = {
    "expander": "[data-testid='stExpander'] summary",
    "tab": "[data-testid='stTabs'] [role='tab']",
}


def interact(page, kind: str, label: str) -> None:
    for element in page.query_selector_all(_SELECTORS[kind]):
        if label in (element.inner_text() or "").replace("\n", " "):
            element.click()
            page.wait_for_timeout(600)
            return
    raise AssertionError(f"{kind} not found on the page: {label}")


def verify() -> int:
    port = free_port()
    app = start_app(port)
    failures: list[str] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=os.environ.get("CHROMIUM_PATH") or None,
                args=os.environ.get("CHROMIUM_ARGS", "").split(),
            )
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            browser_obj = Browser(page, f"http://localhost:{port}")
            for name, markers in CHECKS.items():
                browser_obj.open(name, height=1100)
                wait_idle(page)
                texts = [page.evaluate("() => document.body.innerText")]
                for kind, label in INTERACTIONS.get(name, []):
                    interact(page, kind, label)
                    texts.append(page.evaluate("() => document.body.innerText"))
                problems = [m for m in markers if not any(m in text for text in texts)]

                selects = page.evaluate(
                    "() => Array.from(document.querySelectorAll('input[aria-label]'))"
                    ".map(el => el.getAttribute('aria-label') || '')"
                )
                if name in NO_ALGORITHM_SELECT and "Algorithm" in selects:
                    problems.append("unexpected single-algorithm selectbox")
                absent = sorted(SELECT_LABELS.get(name, set()) - set(selects))
                if absent:
                    problems.append(f"missing selectboxes: {absent}")
                if name in NO_IMAGE_FALLBACK and any("[image:" in text for text in texts):
                    problems.append("an image fell back to a text label")

                print(f"{'ok  ' if not problems else 'FAIL'}  {name}  ({len(texts[-1])} chars)")
                for problem in problems:
                    failures.append(f"{name}: {problem}")
                    print(f"      {problem}")
            browser.close()
    finally:
        app.terminate()
    if failures:
        print("\nFAILURES")
        for failure in failures:
            print(" -", failure)
        return 1
    print("\nall pages verified")
    return 0


def main() -> None:
    raise SystemExit(verify())


if __name__ == "__main__":
    main()
