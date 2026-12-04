import json

import numpy as np
import streamlit as st
from PIL import Image

from components.headers import heading, section
from components.media_viewer import image_panel
from services.dataset_service import (MANIFEST_RELATIVE, available_manifest_rows,
                                     image_and_label_paths, load_approved_manifest,
                                     load_rgb_image)
from services.session_service import _adaptive_preprocessor, context
from utils.resources import resource_path, resolve_data_root


@st.cache_data(show_spinner=False, max_entries=3)
def image_index(path: str, modified: int, size: int):
    return load_approved_manifest(resource_path(MANIFEST_RELATIVE))


settings, mode = context()
heading("Adaptive pipeline", "Execute the frozen Phase 4c image-quality router on actual dataset pixels.", mode)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")
if root is None:
    st.error(source)
    st.stop()
try:
    manifest_path = resource_path(MANIFEST_RELATIVE)
    data = available_manifest_rows(
        image_index(str(manifest_path), manifest_path.stat().st_mtime_ns,
                    manifest_path.stat().st_size),
        root,
    )
    policy_path = resource_path("phase4c/outputs/20261204_112431_834520/frozen_adaptive_policy.json")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
except (OSError, ValueError, UnicodeError, json.JSONDecodeError) as error:
    st.error(f"Phase 4c resources are not readable: {error}")
    st.stop()

uid = st.session_state.get("selected_dataset_image")
choices = data.iloc[:100]["image_uid"].tolist()
if uid and uid in data["image_uid"].values and uid not in choices:
    choices.insert(0, uid)
selected = st.selectbox("Approved dataset image", choices,
                        index=choices.index(uid) if uid in choices else 0,
                        key="adaptive_selected_image")
row = data.loc[data["image_uid"] == selected].iloc[0]
st.session_state["selected_dataset_image"] = selected
try:
    image_path, label_path = image_and_label_paths(root, row)
    image = load_rgb_image(image_path)
except (OSError, ValueError) as error:
    st.error(f"Selected source image could not be read: {error}")
    st.stop()

st.warning("This is an exploratory Phase 4c policy. Its router score is uncalibrated; testing used synthetic corruption conditions and does not establish real-camera quality detection.")
if st.button("Run frozen adaptive router", type="primary"):
    try:
        processor = _adaptive_preprocessor()
        prepared = processor.prepare(image)
        st.session_state["adaptive_result"] = (selected, prepared)
    except (OSError, ValueError, ImportError) as error:
        st.error(f"Adaptive preprocessing could not run: {error}")

saved = st.session_state.get("adaptive_result")
prepared = saved[1] if saved and saved[0] == selected else None
columns = st.columns(2, gap="medium")
with columns[0]:
    image_panel("Original image", image, selected)
with columns[1]:
    image_panel("Adaptive output", prepared.inference if prepared else None,
                prepared.label if prepared else "Run the frozen router to inspect its real decision.")
if prepared:
    section("Actual processing trace")
    st.write("1. Decode selected dataset image to RGB uint8.")
    st.write("2. Convert to BGR and compute the Phase 4c 25-feature image-quality vector.")
    st.write("3. Run the verified local quality-router artifact and apply the frozen 0.50 confidence gate.")
    st.write(f"4. Selected action from the recorded action set: `{prepared.label}`.")
    st.write("5. Preserve source shape and uint8 dtype; detector preprocessing remains Ultralytics letterbox/normalization.")
    st.caption(f"Router source: `phase4c/outputs/20261204_112431_834520/quality_router.joblib` · "
               f"Policy: `{policy_path}` · Image: `{image_path}`")
with st.expander("Frozen policy and scientific limits"):
    st.json({key: policy[key] for key in ("gate", "actions", "oracle", "fit_split",
                                          "gate_split", "historical_test_completed",
                                          "historical_combined_gain_pp", "limitations")
             if key in policy})
