#!/usr/bin/env python3
"""Start the application and capture the screenshots used in the README and report.

Usage (from the repository root)::

    pip install -r requirements-dev.txt
    playwright install chromium
    python scripts/capture_screenshots.py

Set ``CHROMIUM_PATH`` to use an already installed Chromium instead of Playwright's.
Images are written to ``docs/screenshots/``.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
WIDTH = 1440


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_app(port: int) -> subprocess.Popen:
    command = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
        "--server.port", str(port), "--server.headless", "true",
        "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL)
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=2):
                return process
        except OSError:
            time.sleep(0.5)
    process.terminate()
    raise RuntimeError("the application did not start within 60 seconds")


def wait_idle(page: Page, extra: float = 1.0, timeout: float = 180) -> None:
    """Wait until Streamlit has finished running the page script."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=60_000)
    start, quiet = time.time(), 0
    while time.time() - start < timeout and quiet < 3:
        running = page.evaluate(
            """() => {
                const app = document.querySelector('[data-testid="stApp"]');
                return (app && app.getAttribute('data-test-script-state') === 'running')
                    || !!document.querySelector(
                        '[data-testid="stSpinner"], [data-testid="stProgress"]');
            }"""
        )
        quiet = 0 if running else quiet + 1
        time.sleep(0.4)
    time.sleep(extra)


class Browser:
    def __init__(self, page: Page, base: str) -> None:
        self.page, self.base = page, base

    def open(self, path: str, height: int = 1000) -> None:
        self.page.set_viewport_size({"width": WIDTH, "height": height})
        self.page.goto(f"{self.base}/{path}", wait_until="load")
        wait_idle(self.page, 1.5)

    def click(self, label: str, wait: float = 1.0) -> None:
        self.page.get_by_role("button", name=label, exact=True).first.click()
        wait_idle(self.page, wait)

    def tab(self, label: str) -> None:
        self.page.get_by_role("tab", name=label).first.click()
        wait_idle(self.page, 1.0)

    def choose(self, widget: str, option: str) -> None:
        """Pick ``option`` in the multiselect box labelled ``widget`` and check that it took."""
        box = self.page.get_by_label(widget, exact=False).first
        chip = self.page.locator(f'[data-tag][aria-label="{option}"]')
        for _ in range(5):
            wait_idle(self.page, 0.5)
            box.click()
            box.fill("")
            box.press_sequentially(option.split(" (")[0])  # long lists render only what is visible
            try:
                target = self.page.get_by_role("option", name=option, exact=True).first
                target.click(timeout=5_000)
            except PlaywrightTimeoutError:
                pass  # the list closed before the click: try again
            wait_idle(self.page, 0.5)
            self.page.locator("h1").first.click()  # close the list
            wait_idle(self.page, 0.5)
            if chip.count():
                return
        raise RuntimeError(f"could not select {option!r} in {widget!r}")

    def expect(self, text: str) -> None:
        """Fail loudly rather than save a screenshot that does not show what it should."""
        self.page.get_by_text(text).first.wait_for(timeout=30_000)

    def save(self, name: str) -> None:
        self.page.screenshot(path=OUT / f"{name}.png")
        print("captured", name)


def capture(browser: Browser) -> None:
    browser.open("", 1100)
    browser.save("home")

    browser.open("architectures", 1300)
    browser.save("architectures")

    browser.open("vacuum", 1300)
    for _ in range(14):
        browser.click("Step", 0.3)
    browser.save("vacuum_simulation")
    browser.tab("Compare all five agents")
    browser.click("Compare all five agents", 4)
    browser.save("vacuum_comparison")

    browser.open("destination", 1150)
    browser.page.get_by_text("Obstacles and blocked paths").click()
    browser.choose("Hidden blockages", "Computer Lab - Engineering (125)")
    # the dotted red edge is drawn once the app has rebuilt the agent with the blockage
    browser.page.get_by_text("Press Step or Start").wait_for()
    wait_idle(browser.page, 2.0)
    browser.click("Run to end", 2)
    browser.expect("1 blocked connection(s) known")
    browser.save("destination_replanning")
    browser.tab("Search trace")
    browser.save("destination_search_trace")

    browser.open("comparison", 1500)
    browser.save("algorithm_comparison")

    browser.open("learning", 1150)
    browser.click("Train", 6)
    browser.save("learning_q_learning")

    browser.open("analytics", 1500)
    browser.click("Run benchmark", 4)
    browser.save("analytics")

    browser.open("documentation", 1100)
    browser.save("documentation")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    port = free_port()
    app = start_app(port)
    try:
        with sync_playwright() as playwright:
            executable = os.environ.get("CHROMIUM_PATH")
            args = os.environ.get("CHROMIUM_ARGS", "").split()
            chromium = playwright.chromium.launch(executable_path=executable, args=args)
            page = chromium.new_page()
            capture(Browser(page, f"http://localhost:{port}"))
            chromium.close()
    finally:
        app.terminate()
        app.wait(timeout=30)


if __name__ == "__main__":
    main()
