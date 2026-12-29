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

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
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
def documents() -> list[str]:
    """The document labels the documentation page offers, in the order it offers them."""
    found = []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        first = path.read_text(encoding="utf-8").lstrip().splitlines()
        title = first[0].lstrip("# ").strip() if first else path.stem
        found.append(f"{title} ({path.relative_to(ROOT)})")
    return found


def pick_select(page, label: str, option: str) -> None:
    """Choose ``option`` in the selectbox labelled ``label``."""
    box = page.locator(f'input[aria-label="{label}"]').first
    for _ in range(5):
        box.click()
        page.wait_for_timeout(300)
        box.press_sequentially(option.split(" (")[0])
        try:
            page.get_by_role("option", name=option, exact=True).first.click(timeout=5_000)
        except PlaywrightTimeoutError:
            pass  # the list closed before the click: retry
        page.wait_for_timeout(800)
        # A selectbox shows its value in an input, which is not part of innerText.
        if box.input_value() == option:
            return
    raise AssertionError(f"could not select {option!r} in the {label!r} selectbox")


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

                print(f"{'ok  ' if not problems else 'FAIL'}  {name}  ({len(texts[-1])} chars)")
                for problem in problems:
                    failures.append(f"{name}: {problem}")
                    print(f"      {problem}")

            # The documentation page shows one document at a time: check each of them, so that a
            # broken image path in any document is caught rather than only in the default one.
            browser_obj.open("documentation", height=1100)
            wait_idle(page)
            for option in documents():
                pick_select(page, "Document", option)
                wait_idle(page, 0.5)
                text = page.evaluate("() => document.body.innerText")
                doc_problems = []
                if "[image:" in text:
                    doc_problems.append("an image fell back to a text label")
                if "Download the practical report (DOCX)" not in text:
                    doc_problems.append("the report download is missing")
                print(f"{'ok  ' if not doc_problems else 'FAIL'}  documentation / {option}"
                      f"  ({len(text)} chars)")
                for problem in doc_problems:
                    failures.append(f"documentation ({option}): {problem}")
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
