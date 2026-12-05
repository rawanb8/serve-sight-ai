
from html import escape

import streamlit as st

from core.detection import (
    missing_model_dependencies,
    model_spec
)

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
    "Research & Conclusions": "school"
}


def sidebar(settings, pages, selected):

    start(settings)

    with st.sidebar:

        st.html(f"""
        <div class="ts-brand">
          <div class="ts-logo" aria-hidden="true">
            <span></span>
          </div>
          <div>
            <strong>{escape(settings.name)}</strong>
            <small>{escape(settings.subtitle)}</small>
          </div>
        </div>

        <div class="ts-nav-label">
            WORKSPACE
        </div>
        """)

        for page in pages:

            icon = ICONS.get(
                page.title,
                "description"
            )

            if page.url_path == selected.url_path:

                with st.container(key="current_navigation"):

                    st.page_link(
                        page,
                        label=page.title,
                        icon=f":material/{icon}:",
                        width="stretch"
                    )

            else:

                st.page_link(
                    page,
                    label=page.title,
                    icon=f":material/{icon}:",
                    width="stretch"
                )

        st.html(
            '<div class="ts-nav-label ts-runtime">'
            'ANALYSIS SETTINGS'
            '</div>'
        )

        st.selectbox(
            "Analysis mode",
            ("model",),
            key="mode",
            format_func=lambda _: "Live model",
            disabled=True
        )

        spec, _ = model_spec(settings)

        missing = missing_model_dependencies()

        available = (
            "Model configuration pending"
            if spec is None
            else f"Runtime packages missing: {', '.join(missing)}"
            if missing
            else "Model configuration loaded on inference"
        )

        st.html(
            f'<div class="ts-model">'
            f'<span></span>{available}'
            f'</div>'
        )

        st.html(
            '<div class="ts-project">'
            'IMAGE PROCESSING PROJECT<br>'
            '<strong>Phase 5 · Table Monitoring</strong>'
            '</div>'
        )
