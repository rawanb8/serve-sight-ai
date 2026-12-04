from pathlib import Path

from streamlit.testing.v1 import AppTest


def run(page=None, mode=None):
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=15).run()
    if mode:
        if app.selectbox(key="mode").value != mode:
            app.selectbox(key="mode").set_value(mode).run()
    if page:
        app.switch_page(f"views/{page}.py").run()
    assert_healthy(app)
    return app


def assert_healthy(app):
    assert not app.exception
    assert not app.error, [item.value for item in app.error]


def test_every_page_loads():
    for page in ("overview", "dataset_explorer", "image_lab", "adaptive_pipeline",
                 "live_detection", "experiments", "evaluation", "research"):
        run(page)


def test_model_mode_has_no_fixture_fallback():
    app = run("live_detection", mode="model")
    assert_healthy(app)
    assert app.selectbox(key="mode").value == "model"
