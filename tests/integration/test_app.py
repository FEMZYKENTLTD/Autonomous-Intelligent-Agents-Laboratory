"""The Streamlit interface, driven headlessly with Streamlit's AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
PAGES = (
    "home",
    "architectures",
    "vacuum",
    "destination",
    "comparison",
    "learning",
    "analytics",
    "education",
    "documentation",
    "about",
)
TIMEOUT = 180


def open_page(name: str) -> AppTest:
    script = f"from aial.interface.views import {name}\n{name}.render()\n"
    app = AppTest.from_string(script, default_timeout=TIMEOUT).run()
    check(app)
    return app


def check(app: AppTest) -> None:
    assert not app.exception, [e.value for e in app.exception]


def click(app: AppTest, label: str) -> AppTest:
    button = next(b for b in app.button if b.label == label)
    button.click().run()
    check(app)
    return app


def test_application_starts():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=TIMEOUT).run()
    check(app)


@pytest.mark.parametrize("name", PAGES)
def test_page_renders(name):
    app = open_page(name)
    assert app.title or app.markdown


def test_vacuum_simulation_controls():
    app = open_page("vacuum")
    click(app, "Step")
    assert len(app.session_state.vac_sim.records) == 1
    click(app, "Run to end")
    assert app.session_state.vac_sim.metrics().complete
    click(app, "Reset")
    assert app.session_state.vac_sim.records == []
    click(app, "Start")
    assert app.session_state.vac_running
    click(app, "Pause")
    assert not app.session_state.vac_running


def test_vacuum_agents_can_be_switched_and_compared():
    app = open_page("vacuum")
    app.selectbox(key="vac_kind").set_value("learning").run()
    click(app, "Run to end")
    assert app.session_state.vac_sim.agent.kind == "learning"
    click(app, "Compare all five agents")
    assert len(app.session_state.vac_comparison[1]) == 5


def test_destination_search_reaches_the_goal():
    app = open_page("destination")
    click(app, "Run to end")
    agent = app.session_state.nav_agent
    assert agent.status == "arrived"
    app.multiselect(key="nav_hidden_campus").set_value(
        [("Computer Lab", "Engineering"), ("Library", "Computer Lab")]
    ).run()
    click(app, "Run to end")
    assert any(step.replanned for step in app.session_state.nav_agent.steps)


def test_algorithm_comparison_benchmark():
    app = open_page("comparison")
    app.selectbox(key="cmp_map").set_value("romania").run()
    check(app)
    click(app, "Run all-pairs benchmark")
    assert len(app.session_state.cmp_pairs[1]) == 4


def test_learning_laboratory_training():
    app = open_page("learning")
    next(n for n in app.number_input if n.label == "Training episodes").set_value(200)
    click(app, "Train")
    assert app.session_state.lab_policy.config.episodes == 200
    click(app, "Learn the route")


def test_analytics_benchmarks():
    app = open_page("analytics")
    next(n for n in app.number_input if n.label == "Buildings").set_value(8)
    click(app, "Run benchmark")
    assert len(app.session_state.agent_runs[1]) == 40
    click(app, "Solve every start–destination pair")


def test_vacuum_custom_environment_and_weights():
    app = open_page("vacuum")
    next(r for r in app.radio if r.label == "Building").set_value("Random").run()
    check(app)
    app.selectbox(key="vac_kind").set_value("utility_based").run()
    app.selectbox(key="vac_profile").set_value("Custom").run()
    check(app)
    slider = next(s for s in app.slider if s.label == "Penalty per dirt unit left")
    slider.set_value(50.0).run()
    check(app)
    name = app.session_state.vac_sim.scenario.name
    app.selectbox(key=f"sensor_{name}").set_value("full").run()
    app.selectbox(key=f"dirtmode_{name}").set_value("Random").run()
    check(app)
    click(app, "Run to end")
    assert app.session_state.vac_sim.metrics().complete


def test_vacuum_environment_can_be_changed_during_a_run():
    app = open_page("vacuum")
    click(app, "Run to end")
    before = sum(app.session_state.vac_sim.env.dirt.values())
    room = app.session_state.vac_sim.env.position
    app.selectbox(key="vac_edit").set_value(room).run()
    click(app, "Add dirt")
    assert sum(app.session_state.vac_sim.env.dirt.values()) == before + 1
    click(app, "Add obstacle")  # refused: the agent is standing there
    assert app.error
    click(app, "Let the agent look again")
    click(app, "Run to end")
    assert app.session_state.vac_sim.env.position not in app.session_state.vac_sim.env.dirt


def test_destination_grid_maze_and_blocked_paths():
    app = open_page("destination")
    app.selectbox(key="nav_map").set_value("grid").run()
    check(app)
    click(app, "Run to end")
    assert app.session_state.nav_agent.status == "arrived"
    app.selectbox(key="nav_map").set_value("campus").run()
    app.multiselect(key="nav_closed_campus").set_value(["Innovation Hub"]).run()
    check(app)
    click(app, "Run to end")
    assert app.session_state.nav_agent.status == "unreachable"


def test_architecture_demonstrations():
    app = open_page("architectures")
    for kind in ("simple_reflex", "model_based", "goal_based", "utility_based", "learning"):
        app.toggle(key=f"demo_on_{kind}").set_value(True).run()
        check(app)
