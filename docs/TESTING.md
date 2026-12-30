# Testing

AIAL ships with a test suite that covers the environment, every agent architecture, the search
algorithms, the learning methods, the analytics benchmarks and the Streamlit pages.

## 1. Running the tests

```bash
pip install -r requirements-dev.txt
python -m pytest              # 185 test cases
python -m pytest --cov        # with branch coverage: 93 %
```

The suite takes about two minutes: most of the time is the two end-to-end training fixtures
described below. There is no external service, database or network access.

## 2. Layout

| File | What it covers |
| --- | --- |
| `tests/unit/test_geometry.py` | Grid references and directions, building layouts, carpet and obstacle handling |
| `tests/unit/test_vacuum_world.py` | The energy model, sensor modes, movement, dirt dynamics and input validation |
| `tests/unit/test_agents.py` | The behaviour that distinguishes the five architectures, and the decision records they produce |
| `tests/unit/test_search.py` | BFS, DFS, UCS and A*: correctness, optimality conditions, re-opening, error handling |
| `tests/unit/test_navigation.py` | The destination-search agent: hidden blockages, discovery, replanning |
| `tests/unit/test_learning.py` | Q-learning, the reward model, the state encoders, imitation |
| `tests/unit/test_analytics.py` | Benchmark runners and the result tables |
| `tests/unit/test_maps.py` | Location graphs, map presets and import/export |
| `tests/integration/test_exercises.py` | End-to-end runs of both practical exercises |
| `tests/integration/test_app.py` | The Streamlit interface, driven headlessly with Streamlit's `AppTest` |

`tests/conftest.py` provides the shared helpers: a `corridor()` factory for small one-row worlds,
and a session-scoped `local_policy` fixture that trains the default local-feature Q-table once for
the whole session.

## 3. What is tested, and why

**Unit tests** pin down the properties the rest of the project depends on. The energy model is
checked per action (hard floor, carpet, bump, suck, stop). The search algorithms are checked for
the guarantees each one makes: BFS returns the shortest path in connections but not necessarily the
cheapest, UCS and A* return a cheapest path, DFS is complete but not optimal, A* re-opens a node
when a cheaper route is found and the heuristic admissibility and consistency checks agree with the
algorithm's optimality on the built-in maps. Agent tests check that each architecture produces the
decisions its own rules require - for example that the reflex agent never declares the job done,
that the goal-based agent replans when its target becomes clean, and that the utility agent picks
the action its utility function scores highest.

**Integration tests** run the real objects end to end. Every agent is run over every preset
building and must finish it clean, with the expected finish reason. The action log is checked
against the reported metrics (the number of steps, the number of SUCK actions, the final energy).
Dirt that re-appears is cleaned once the agent can sense it. An exhausted battery stops the run.
Scenarios saved to JSON are reloaded and give the same results. Every start-destination pair on the
campus map is reached by every algorithm.

**Interface tests** drive the Streamlit pages with `AppTest`, asserting that no exception is raised
on any page and that the controls work: *Step* advances the simulation, *Run to end* completes a
run, *Reset* clears it, agents can be switched and compared, a destination search reaches its goal,
the algorithm comparison runs, training completes, and the environment can be modified while the
agent is running.

## 4. How the results are verified

The numbers in [docs/RESULTS.md](RESULTS.md) are not typed in: they are produced.

- `scripts/reproduce_results.py` runs every experiment with a fixed seed and writes
  `docs/RESULTS.md` and `docs/results/results.json`. Changing the script changes the document; the
  document is never edited by hand.
- The same script is the reference implementation of the experiment: the application and the
  benchmarks call the same agent, environment and search code, so a number in the documentation
  corresponds to a number the user can reproduce in the app.
- Where a result is a claim about an algorithm (for example that A* finds a cheapest route), the
  test suite asserts the property on the built-in maps as well as reporting the aggregate number.

## 5. Verifying the user interface

`scripts/capture_screenshots.py` starts the application headlessly, drives each page with
Playwright, and writes the screenshots in `docs/screenshots/`. The script asserts that each page
reached the state it is supposed to show - a page that rendered without an error but showed the
wrong thing fails the script - and then the images are reviewed by eye.

`scripts/verify_pages.py` checks the same pages mechanically. It opens each page, performs the
interactions needed to reveal the controls behind expanders and tabs, and asserts that the expected
text and controls are present and that the expected ones are not: the comparison page runs all four
algorithms and must not offer a single-algorithm choice, and the documentation page must render the
repository's images rather than fall back to a text label.

```bash
python scripts/verify_pages.py          # needs a Chromium binary (see capture_screenshots.py)
```

## 6. Known limits of the suite

- The suite covers the two practical exercises and the reference pages; it is not a randomised
  fuzz test over every possible scenario.
- Screenshot capture is not part of the default test run; it needs `playwright install chromium`
  and is run separately.
- The static browser tests mock the Google embed request. Google Maps is contacted only when the
  picker is used; interactive click-to-pick additionally requires a site-configured API key.
- `python-docx` and `matplotlib` are used by `scripts/build_report.py`; they are dev-only
  dependencies, so a minimal install of the application does not need them.
