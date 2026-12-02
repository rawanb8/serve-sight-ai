from pathlib import Path

from streamlit.testing.v1 import AppTest


def run(page=None, mode=None):
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=15).run()
    if mode:
        app.selectbox(key="mode").set_value(mode).run()
    if page:
        app.switch_page(f"views/{page}.py").run()
    assert_healthy(app)
    return app


def assert_healthy(app):
    assert not app.exception
    assert not app.error, [item.value for item in app.error]


def test_every_page_loads():
    for page in ("overview", "image_analysis", "video_monitoring", "activity_alerts", "research"):
        run(page)


def test_image_analysis_survives_navigation_but_reset_clears_it():
    app = run("image_analysis")
    next(item for item in app.button if item.label == "Analyze image").click().run()
    assert_healthy(app)
    saved = app.session_state.image_result[1]
    assert saved.simulated
    app.switch_page("views/overview.py").run()
    app.switch_page("views/image_analysis.py").run()
    assert_healthy(app)
    assert app.session_state.image_result[1].session_id == saved.session_id
    next(item for item in app.button if item.label == "Reset analysis").click().run()
    assert "image_result" not in app.session_state


def test_video_analysis_and_frame_navigation():
    app = run("video_monitoring")
    next(item for item in app.button if item.label == "Start analysis").click().run()
    assert_healthy(app)
    assert len(app.session_state.video_result[2]) == 4
    assert app.session_state.video_frame == 0
    next(item for item in app.button if item.label == "Next").click().run()
    assert_healthy(app)
    assert app.session_state.video_frame == 1
    next(item for item in app.button if item.label == "Previous").click().run()
    assert app.session_state.video_frame == 0


def test_acknowledging_alert_survives_navigation():
    app = run("activity_alerts")
    button = next(item for item in app.button if item.label == "Acknowledge" and not item.disabled)
    alert_id = button.key.split(":")[1]
    button.click().run()
    app.switch_page("views/overview.py").run()
    app.switch_page("views/activity_alerts.py").run()
    assert_healthy(app)
    state = next(item.state for item in app.session_state["history:demo"].cleaning.alerts
                 if item.alert_id == alert_id)
    assert state == "Acknowledged"


def test_model_mode_has_no_fixture_fallback():
    app = run("image_analysis", mode="model")
    assert any("Checkpoint" in item.value for item in app.info)
    assert next(item for item in app.button if item.label == "Analyze image").disabled
    assert "image_result" not in app.session_state
