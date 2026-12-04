import json

import pandas as pd
import streamlit as st

from components.headers import heading, section
from services.session_service import context
from utils.resources import resource_path, resolve_data_root


settings, mode = context()
heading("Restaurant overview", "Research-backed dataset and detector status · no simulated live activity.", mode,
        featured=True)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")
if root is None:
    st.error(source)
    st.stop()

try:
    summary_path = resource_path("results/phase1_v2/metrics/dataset_summary.csv")
    summary = pd.read_csv(summary_path)
    class_counts_path = resource_path("results/phase1_v2/metrics/class_counts.csv")
    class_counts = pd.read_csv(class_counts_path)
    required = {"dataset", "images"}
    if not required.issubset(summary.columns):
        raise ValueError("Phase 1 dataset summary does not contain dataset and images columns.")
    if not {"class_name", "annotations"}.issubset(class_counts.columns):
        raise ValueError("Phase 1 annotation summary does not contain class_name and annotations columns.")
except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as error:
    st.error(f"Verified dataset statistics are unavailable: {error}")
    st.stop()

total_images = int(pd.to_numeric(summary["images"], errors="raise").sum())
total_annotations = int(pd.to_numeric(class_counts["annotations"], errors="raise").sum())
metric_columns = st.columns(4)
metric_columns[0].metric("Indexed images", f"{total_images:,}")
metric_columns[1].metric("Source datasets", f"{summary['dataset'].nunique():,}")
metric_columns[2].metric("Recorded annotations", f"{total_annotations:,}")
metric_columns[3].metric("Dataset version", "Phase 1 v2")

chart, evaluation = st.columns([1.3, 1], gap="medium")
with chart:
    with st.container(border=True):
        section("Verified dataset inventory", "Phase 1 v2 · project CSV")
        st.bar_chart(summary.set_index("dataset")["images"], y_label="Images")
        st.dataframe(summary, hide_index=True, width="stretch")
with evaluation:
    with st.container(border=True):
        section("Recorded detector evaluation", "Phase 4 · historical test")
        try:
            metrics_path = resource_path("phase4/outputs/20261204_011827_962523/final_system_metrics.json")
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            detector = data["detector_metrics"]
            st.metric("mAP@0.50", f"{detector['mAP50']:.1%}")
            st.metric("Macro F1", f"{detector['macro_F1']:.1%}")
            st.metric("Dirty-table recall", f"{detector['dirty_recall']:.1%}")
            st.caption(f"{data['evaluation_split']} · {data['test_images']} images · "
                       f"{data['test_rois']} annotated regions")
            st.warning("Historical test results were previously inspected; they are not a pristine independent estimate.")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            st.error(f"Recorded Phase 4 evaluation could not be read: {error}")

with st.container(border=True):
    section("Presentation workflow", "Each figure below is traceable to a project resource.")
    st.markdown(
        "- Dataset Explorer: approved manifest, raw images and ground-truth labels.\n"
        "- Image Processing Lab: the recorded image-processing operators.\n"
        "- Adaptive Pipeline: Phase 4c router and frozen gate, marked exploratory.\n"
        "- Live Table Detection: local checkpoint predictions on the selected dataset image."
    )
    st.page_link("views/dataset_explorer.py", label="Open approved dataset", icon=":material/database:")
