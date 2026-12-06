import logging

import streamlit as st

from components.sidebar import sidebar
from utils.configuration import load_settings
from utils.paths import ROOT


st.set_page_config(
    page_title="ServeSight AI",
    page_icon=":material/table_restaurant:",
    layout="wide",
    initial_sidebar_state="expanded",
)


try:
    settings = load_settings()

except ValueError as error:
    st.error(str(error))
    st.stop()


stylesheet = ROOT / "assets" / "styles.css"

if stylesheet.is_file():

    st.html(
        "<style>"
        + stylesheet.read_text(encoding="utf-8")
        + "</style>"
    )


PAGE_CONFIG = (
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


pages = [
    st.Page(
        f"views/{file}.py",
        title=title,
        default=index == 0,
    )
    for index, (file, title)
    in enumerate(PAGE_CONFIG)
]


selection = st.navigation(
    pages,
    position="hidden",
)


sidebar(
    settings,
    pages,
    selection,
)


try:

    selection.run()

except Exception as error:

    logging.getLogger(__name__).exception(
        "Page render failed: %s",
        selection.title,
    )

    st.error(
        "The requested operation could not be completed."
    )

    with st.expander("Technical error details"):
        st.exception(error)