import json
import streamlit as st

from components.headers import heading, section
from services.session_service import context
from utils.resources import resolve_data_root

settings, mode = context()
heading("Adaptive pipeline", "Phase 4c quality routing with recorded fallback decisions.", mode)
root, _ = resolve_data_root()
policy = root / "phase4c" / "outputs" / "20261204_112431_834520" / "frozen_adaptive_policy.json" if root else None
if not policy or not policy.is_file():
    st.info("Adaptive routing policy not cached. The final Phase 4c policy will load from the Drive root when mounted.")
else:
    data = json.loads(policy.read_text(encoding="utf-8"))
    section("Frozen adaptive policy")
    st.json({key: data[key] for key in ("gate", "fit_split", "clean_tolerance", "ap_tolerance", "min_gain") if key in data})
    st.caption("No live quality routing is claimed unless the matching quality router artifact is loaded.")
