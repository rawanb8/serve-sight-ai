from html import escape

import streamlit as st

from services.session_service import start


ICONS = {
    "Restaurant Overview": "table_restaurant",
    "Dataset Explorer": "database",
    "Image Processing Lab": "tune",
    "Adaptive Pipeline": "route",
    "Live Table Detection": "image_search",
    "Video Monitoring": "videocam",
    "Experiment Studio": "experiment",
    "Model Evaluation": "analytics",
    "Research & Conclusions": "school",
}


def sidebar(settings, pages, selected):

    start(settings)

    with st.sidebar:

        st.html(
            """
            <div class="ts-brand">
                <div class="ts-logo" aria-hidden="true">
                    <span></span>
                </div>
                <div>
                    <strong>ServeSight AI</strong>
                    <small>Restaurant Table Monitoring</small>
                </div>
            </div>

            <div class="ts-nav-label">WORKSPACE</div>
            """
        )

        for page in pages:

            icon = ICONS.get(
                page.title,
                "description",
            )

            if page.url_path == selected.url_path:

                with st.container(
                    key="current_navigation"
                ):

                    st.page_link(
                        page,
                        label=page.title,
                        icon=f":material/{icon}:",
                        width="stretch",
                    )

            else:

                st.page_link(
                    page,
                    label=page.title,
                    icon=f":material/{icon}:",
                    width="stretch",
                )

        st.html(
            """
            <div class="ts-project">
                COSC 498VII<br>
                <strong>Image Processing Project</strong>
            </div>
            """
        )