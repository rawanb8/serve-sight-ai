import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import draw
from components.headers import heading, section
from services.session_service import context
from utils.resources import resource_path, resolve_data_root


ARTIFACTS = {
    "Phase 2 · adaptive gamma preprocessing":
        "phase2/v2/preprocessing/preprocessing_summary.csv",
    "Phase 3 · detector validation comparison":
        "phase3/outputs/20261204_corrected_phase3/yolo_validation_comparison.csv",
    "Phase 4 · YOLO per-class test metrics":
        "phase4/outputs/20261204_011827_962523/final_evaluation/yolo_per_class.csv",
    "Phase 4 · corruption robustness":
        "phase4/outputs/20261204_011827_962523/robustness/robustness_metrics.csv",
    "Phase 4b · paired restoration comparison":
        "phase4b/outputs/20261204_095212_032740/robustness/historical_paired_comparison.csv",
    "Phase 4c · adaptive gate selection":
        "phase4c/outputs/20261204_112431_834520/robustness/gate_selection.csv",
}


@st.cache_data(show_spinner="Reading recorded experiment output…", max_entries=12)
def recorded_csv(path: str, modified: int, size: int):
    return pd.read_csv(resource_path(path))


settings, mode = context()
heading("Experiment studio", "Interactive plots from recorded research CSVs; no generated metrics.", mode)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")
if root is None:
    st.error(source)
    st.stop()

label = st.selectbox("Recorded experiment", list(ARTIFACTS))
relative = ARTIFACTS[label]
try:
    path = resource_path(relative)
    frame = recorded_csv(relative, path.stat().st_mtime_ns, path.stat().st_size)
except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as error:
    st.error(f"Experiment artifact could not be loaded: {error}")
    st.stop()

section(label)
st.caption(f"Source: `{relative}`")
st.dataframe(frame, hide_index=True, width="stretch")

if "adaptive gamma" in label:
    metric = st.selectbox("Metric", ["brightness", "contrast", "lap_var", "edge_density", "clipping", "ssim"],
                          index=5)
    chart = go.Figure()
    chart.add_bar(x=frame["configuration"], y=frame[metric],
                  marker_color=["#8A5B16" if value == "Baseline" else "#326449"
                                for value in frame["configuration"]])
    chart.update_xaxes(title="Recorded configuration")
    chart.update_yaxes(title=metric)
    draw(chart, 350, dict(l=55, r=16, t=18, b=70))
    st.caption("Phase 2 notebook summary. Values are recorded preprocessing measurements, not detector accuracy.")
elif "validation comparison" in label:
    metric = st.selectbox("Metric", ["mAP50", "mAP50_95", "macro_precision",
                                    "macro_recall", "macro_F1", "ms_per_image"],
                          index=0)
    chart = go.Figure(go.Bar(x=frame["model"], y=frame[metric],
                             marker_color=["#8A5B16", "#326449"]))
    chart.update_xaxes(title="Recorded model")
    chart.update_yaxes(title=metric)
    draw(chart, 350, dict(l=55, r=16, t=18, b=70))
    st.caption("Phase 3 comparison on the leakage-reviewed validation split; it is not the Phase 4 historical test.")
elif "per-class" in label:
    metric = st.selectbox("Metric", [column for column in
                                    ("precision", "recall", "F1", "AP50", "AP50_95")
                                    if column in frame.columns], index=2)
    chart = go.Figure(go.Bar(x=frame["class_name"], y=frame[metric],
                             marker_color=["#8A5B16", "#326449", "#9F4538"]))
    chart.update_xaxes(title="Detected class")
    chart.update_yaxes(title=metric, range=[0, 1])
    draw(chart, 350, dict(l=55, r=16, t=18, b=70))
    st.caption("Per-class metrics are recorded from the Phase 4 historical test split.")
elif "corruption robustness" in label:
    metric = st.selectbox("Metric", ["mAP50", "mAP50_95", "macro_F1", "dirty_recall"])
    subset = frame[frame["metric"] == metric].copy()
    subset["condition"] = subset["corruption"].astype(str) + " · " + subset["severity"].astype(str)
    chart = go.Figure()
    chart.add_bar(x=subset["condition"], y=subset["baseline"], name="Original")
    chart.add_bar(x=subset["condition"], y=subset["score"], name="Corrupted")
    chart.update_layout(barmode="group")
    chart.update_yaxes(title=metric)
    draw(chart, 390, dict(l=55, r=16, t=18, b=110))
    st.caption("Corruption experiments use the project's recorded synthetic corruption conditions.")
elif "paired restoration" in label:
    metric = st.selectbox("Metric", ["mAP50", "mAP50_95", "macro_F1", "dirty_F1", "small_recall"])
    subset = frame.copy()
    subset["condition"] = subset["kind"].astype(str) + " · " + subset["severity"].astype(str)
    chart = go.Figure()
    chart.add_bar(x=subset["condition"], y=subset[f"{metric}_before"], name="Before")
    chart.add_bar(x=subset["condition"], y=subset[f"{metric}_after"], name="After selected restoration")
    chart.update_layout(barmode="group")
    chart.update_yaxes(title=metric, rangemode="tozero")
    draw(chart, 390, dict(l=55, r=16, t=18, b=110))
    st.caption("Phase 4b targeted restoration comparison; a selected transform is not evidence of universal improvement.")
else:
    chart = go.Figure(go.Scatter(x=frame["gate"], y=frame["combined_gain"],
                                 mode="lines+markers", name="Combined gain"))
    chart.add_hline(y=0, line_dash="dash", line_color="#9F4538")
    chart.update_xaxes(title="Router confidence gate")
    chart.update_yaxes(title="Combined gain (fraction)")
    draw(chart, 340, dict(l=65, r=16, t=18, b=55))
    st.caption("Phase 4c gate selection used validation calibration; the router score is not a calibrated probability.")
