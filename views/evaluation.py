import json
import pandas as pd
import streamlit as st

from components.headers import heading, section
from services.session_service import context
from utils.resources import resolve_data_root

settings, mode = context()
heading("Model evaluation", "Recorded historical-test metrics and limitations.", mode)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")
if root:
    metrics = root / "phase4" / "outputs" / "20261204_011827_962523" / "final_system_metrics.json"
    if metrics.is_file():
        data = json.loads(metrics.read_text(encoding="utf-8"))
        section("Detector metrics")
        st.json(data["detector_metrics"])
        section("Evaluation context")
        st.json({"evaluation_split": data["evaluation_split"], "test_images": data["test_images"], "test_rois": data["test_rois"]})
        st.warning("Historical test: previously inspected and not a pristine independent test.")
        st.write("Limitations")
        st.write("\n".join(f"- {item}" for item in data["limitations"]))
    else:
        st.info("Final system metrics artifact is unavailable.")
else:
    st.info("Mount the authoritative Drive root or cache the final metric artifacts.")
