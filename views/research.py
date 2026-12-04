import pandas as pd
import streamlit as st

from components.charts import artifact_chart
from components.empty_states import empty
from components.headers import heading, section
from components.media_viewer import panel_title
from services.csv_service import read_csv
from services.research_service import PHASES, artifact_path, read_manifest
from services.session_service import context


@st.cache_data(show_spinner=False, max_entries=24)
def load_table(path, revision, columns):
    return read_csv(path, columns)


settings, mode = context()
heading("Research & evaluation", "Dataset analysis, enhancement experiments and model evaluation.", mode, research=True)
with st.container(border=True, key="card_methodology"):
    section("Analysis methodology", "Phase 5 integration plan")
    stages = ("Media input", "Decode into RGB", "Research preprocessing", "Model inference",
              "Structured detections", "Tracking & alerts")
    st.html('<ol class="ts-flow" aria-label="Analysis methodology stages">'
            + "".join(f"<li>{name}</li>" for name in stages) + "</ol>")
    st.caption("Approved image/annotation browsing, notebook-derived image operators and the Phase 4 model are integrated. Video table identity tracking remains unavailable for arbitrary uploaded footage.")

artifacts, errors = read_manifest(settings)
for message in errors:
    st.warning(message)
with st.container(border=True, key="card_research_phase"):
    section("Research phases")
    phases = list(PHASES)
    phase = st.segmented_control("Research phase", phases, default=phases[0],
                                 format_func=lambda value: f"Phase {value}", selection_mode="single") or phases[0]
    title, sections = PHASES[phase]
    panel_title(title)
    relevant = [item for item in artifacts if item.phase == phase]
    if not relevant and not errors:
        empty("Research artifacts pending", "Completed datasets and evaluation results will appear once they’re mapped in the research manifest.")
    elif not relevant:
        st.info("Research artifacts cannot be listed until the manifest errors above are resolved.")
    for name in sections:
        entries = [item for item in relevant if item.section == name]
        with st.expander(name, expanded=bool(entries)):
            if not entries:
                st.caption("Awaiting a mapped research artifact.")
            for item in entries:
                st.markdown(f"**{item.title}**")
                try:
                    path = artifact_path(settings, item)
                    data = load_table(path, path.stat().st_mtime_ns, tuple(item.required_columns))
                    st.dataframe(data, hide_index=True, width="stretch")
                    if item.x and item.y:
                        if pd.api.types.is_numeric_dtype(data[item.y]) and data[item.y].notna().any():
                            artifact_chart(data, item.x, item.y)
                        else:
                            st.caption("The configured chart requires a numeric y column.")
                except FileNotFoundError:
                    st.info("Mapped CSV file pending.")
                except (OSError, ValueError) as error:
                    st.warning(str(error))
