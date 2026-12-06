
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = (
    Path(__file__).resolve().parents[1]
    / "app.py"
)


PAGES = (
    "overview",
    "dataset_explorer",
    "image_lab",
    "adaptive_pipeline",
    "live_detection",
    "video_monitoring",
    "experiments",
    "evaluation",
    "research",
)


def assert_healthy(app):

    assert not app.exception, [
        str(item.value)
        for item in app.exception
    ]

    assert not app.error, [
        str(item.value)
        for item in app.error
    ]


def run(page=None):

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=60,
    ).run()

    if page:

        app.switch_page(
            f"views/{page}.py"
        ).run()

    assert_healthy(app)

    return app


def test_every_page_loads():

    for page in PAGES:

        run(page)


def test_model_mode_is_preserved():

    app = run(
        "live_detection"
    )

    assert (
        app.session_state["mode"]
        == "model"
    )


def test_removed_analysis_mode_dropdown():

    app = run()

    labels = [
        widget.label
        for widget in app.selectbox
    ]

    assert (
        "Analysis mode"
        not in labels
    )


def test_image_processing_controls():

    app = run(
        "image_lab"
    )

    labels = [
        widget.label
        for widget in app.radio
    ]

    assert (
        "Configuration"
        in labels
    )

    buttons = [
        button.label
        for button in app.button
    ]

    assert (
        "Run processing"
        in buttons
    )


def test_detection_policy_controls():

    app = run(
        "live_detection"
    )

    controls = [
        radio
        for radio in app.radio
        if radio.label
        == "Preprocessing policy"
    ]

    assert controls

    assert controls[0].options == [
        "Original",
        "Adaptive",
        "Compare both",
    ]


def test_video_upload_page():

    app = run(
        "video_monitoring"
    )

    buttons = [
        button.label
        for button in app.button
    ]

    assert (
        "Analyze video"
        in buttons
    )
