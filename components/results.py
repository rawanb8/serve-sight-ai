import pandas as pd
import streamlit as st

from core.contracts import Status
from services.csv_service import PREDICTIONS, download_bytes


def prediction_table(settings, rows, key):
    details = [row for row in rows if "detection_id" in row]
    options = [status.value for status in Status if status != Status.UNKNOWN]
    selected = st.multiselect("Filter by status", options, key=f"{key}:filter",
                              format_func=lambda status: settings.status(status)["label"])
    visible = [row for row in details if not selected or row["canonical_class"] in selected]
    if visible:
        st.dataframe(pd.DataFrame([{
            "Table": row["table_id"] or "Unassigned", "Detection": row["detection_id"],
            "Status": settings.status(row["canonical_class"])["label"],
            "Confidence": f"{row['confidence']:.0%}",
            "Box (xyxy)": ", ".join(str(row[edge]) for edge in ("x1", "y1", "x2", "y2"))
        } for row in visible]), hide_index=True, width="stretch")
    else:
        st.caption("No detections to display." if not details else "No detections match this filter.")


def export_predictions(rows, session, label="Download results CSV"):
    st.download_button(label, download_bytes(PREDICTIONS, rows),
                       f"{session.mode}-{session.kind}-{session.session_id}.csv", "text/csv", on_click="ignore")
