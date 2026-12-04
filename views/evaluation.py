import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import draw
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
        per_class_path = root / "phase4" / "outputs" / "20261204_011827_962523" / "final_evaluation" / "yolo_per_class.csv"
        if per_class_path.is_file():
            per_class = pd.read_csv(per_class_path)
            chart = go.Figure()
            for metric, color in (("precision", "#8A5B16"), ("recall", "#326449"), ("F1", "#9F4538")):
                if metric in per_class.columns:
                    chart.add_bar(x=per_class["class_name"], y=per_class[metric],
                                  name=metric, marker_color=color)
            chart.update_layout(barmode="group")
            chart.update_xaxes(title="Class")
            chart.update_yaxes(title="Recorded score", range=[0, 1])
            draw(chart, 350, dict(l=55, r=16, t=18, b=70))
            st.caption("Source: Phase 4 `yolo_per_class.csv`; historical test evaluation.")
        confusion_path = root / "phase4" / "outputs" / "20261204_011827_962523" / "final_evaluation" / "yolo_confusion.png"
        if confusion_path.is_file():
            st.image(confusion_path, caption="Recorded YOLO confusion matrix · Phase 4")
        else:
            st.info("Recorded YOLO confusion-matrix figure is not available.")
        section("Evaluation context")
        st.json({"evaluation_split": data["evaluation_split"], "test_images": data["test_images"], "test_rois": data["test_rois"]})
        st.warning("Historical test: previously inspected and not a pristine independent test.")
        st.write("Limitations")
        st.write("\n".join(f"- {item}" for item in data["limitations"]))
    else:
        st.info("Final system metrics artifact is unavailable.")
else:
    st.info("Mount the authoritative Drive root or cache the final metric artifacts.")
