
"""TableSense entry point and shared application shell."""

import logging
import streamlit as st

from components.sidebar import sidebar
from utils.configuration import load_settings
from utils.paths import ROOT

st.set_page_config(
    page_title="TableSense",
    page_icon=":material/table_restaurant:",
    layout="wide",
    initial_sidebar_state="auto"
)

try:
    settings = load_settings()

except ValueError as error:
    st.error(str(error))
    st.stop()

st.html(
    "<style>"
    + (ROOT / "assets/styles.css").read_text(encoding="utf-8")
    + "</style>"
)

pages = [
    st.Page(f"views/{file}.py", title=title)
    for file, title in (
        ("overview", "Restaurant Overview"),
        ("dataset_explorer", "Dataset Explorer"),
        ("image_lab", "Image Processing Lab"),
        ("adaptive_pipeline", "Adaptive Pipeline"),
        ("live_detection", "Live Table Detection"),
        ("video_monitoring", "Video Monitoring"),
        ("experiments", "Experiment Studio"),
        ("evaluation", "Model Evaluation"),
        ("research", "Research & Conclusions"),
    )
]

selection = st.navigation(
    pages,
    position="hidden"
)

sidebar(settings, pages, selection)

try:
    selection.run()

except Exception:
    logging.getLogger(__name__).exception(
        "Page render failed: %s",
        selection.title
    )

    st.error(
        "TableSense could not complete this action. "
        "Check the input or restart the app."
    )
