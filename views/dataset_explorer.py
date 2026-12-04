import pandas as pd
import streamlit as st

from components.headers import heading, section
from services.session_service import context
from utils.resources import resolve_data_root

settings, mode = context()
heading("Dataset explorer", "Verified datasets, split counts and leakage controls.", mode)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")

if root is None:
    st.warning("Authoritative project resources are unavailable. Mount Google Drive or build the presentation cache.")
else:
    section("Dataset inventory")
    candidates = [
        root / "results" / "phase1_v2" / "metrics" / "dataset_summary.csv",
        root / "results" / "metrics" / "dataset_summary.csv",
    ]
    inventory = next((path for path in candidates if path.is_file()), None)
    if inventory:
        try:
            data = pd.read_csv(inventory)
            st.dataframe(data, hide_index=True, width="stretch")
            numeric = [column for column in data.columns if pd.api.types.is_numeric_dtype(data[column])]
            if numeric:
                st.bar_chart(data.set_index(data.columns[0])[numeric[0]])
        except (OSError, UnicodeError, pd.errors.ParserError) as error:
            st.error(f"The dataset inventory could not be read: {error}")
    else:
        st.info("Dataset summary pending in the authoritative resource root.")
