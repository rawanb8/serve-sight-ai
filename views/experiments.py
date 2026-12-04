import streamlit as st

from components.headers import heading, section
from services.session_service import context
from utils.resources import resolve_data_root

settings, mode = context()
heading("Experiment studio", "Recorded Phase 4, 4b and 4c comparisons.", mode)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")
if root:
    for label, relative in (
        ("Phase 4", "phase4/outputs/20261204_011827_962523/final_evaluation"),
        ("Phase 4b", "phase4b/outputs/20261204_095212_032740/final_evaluation"),
        ("Phase 4c", "phase4c/outputs/20261204_112431_834520/final_evaluation"),
    ):
        with st.container(border=True):
            section(label)
            folder = root / relative
            if folder.is_dir():
                files = sorted(path.name for path in folder.iterdir() if path.suffix.lower() in {".csv", ".json", ".png"})
                st.write(", ".join(files[:20]) if files else "No recorded artifacts in this folder.")
            else:
                st.caption("Artifact folder unavailable.")
else:
    st.info("Mount the authoritative Drive root to browse recorded experiment outputs.")
