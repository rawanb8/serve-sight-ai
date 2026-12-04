import numpy as np
import streamlit as st
from PIL import Image

from components.headers import heading, section
from components.media_viewer import image_panel
from core.preprocessing import (adaptive_gamma, clahe_luminance, edge_map,
                                gamma_correct, image_quality_metrics,
                                percentile_stretch, spatial_filter)
from services.dataset_service import (MANIFEST_RELATIVE, available_manifest_rows,
                                      image_and_label_paths, load_approved_manifest,
                                      load_rgb_image)
from services.session_service import context
from utils.resources import resource_path, resolve_data_root


@st.cache_data(show_spinner=False, max_entries=3)
def image_index(path: str, modified: int, size: int):
    return load_approved_manifest(resource_path(MANIFEST_RELATIVE))


settings, mode = context()
heading("Image processing lab", "Inspect real dataset pixels using the recorded Phase 2 operators.", mode)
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
except (OSError, ValueError, UnicodeError) as error:
    st.error(f"Approved dataset index could not be loaded: {error}")
    st.stop()

current_uid = st.session_state.get("selected_dataset_image")
choices = data.iloc[:100]["image_uid"].tolist()
if current_uid and current_uid in data["image_uid"].values and current_uid not in choices:
    choices.insert(0, current_uid)
default = choices.index(current_uid) if current_uid in choices else 0
uid = st.selectbox("Approved dataset image", choices, index=default, key="lab_selected_image")
row = data.loc[data["image_uid"] == uid].iloc[0]
st.session_state["selected_dataset_image"] = uid
try:
    image_path, label_path = image_and_label_paths(root, row)
    image = load_rgb_image(image_path)
except (OSError, ValueError) as error:
    st.error(f"Selected source image could not be read: {error}")
    st.stop()

methods = ("Baseline", "Gamma_0.7", "AdaptiveGamma", "Stretch_1_99",
           "CLAHE_2_8x8", "Gaussian_3x3", "Median_3x3", "Canny_50_150")
method = st.selectbox("Processing method", methods, key="lab_method")
gamma = st.slider("Gamma", 0.1, 2.0, 0.7, 0.05, disabled=method not in {"Gamma_0.7", "AdaptiveGamma"})
fingerprint = (uid, method, gamma)
cached = st.session_state.get("lab_processed")
if cached and cached[0] != fingerprint:
    st.session_state.pop("lab_processed")
    cached = None

if st.button("Apply processing operation", type="primary"):
    pixels = np.asarray(image, dtype=np.uint8)
    assessment = None
    if method == "Baseline":
        processed = pixels.copy()
    elif method == "Gamma_0.7":
        processed = gamma_correct(pixels, gamma)
    elif method == "AdaptiveGamma":
        processed, assessment = adaptive_gamma(pixels, gamma)
    elif method == "Stretch_1_99":
        processed = percentile_stretch(pixels)
    elif method == "CLAHE_2_8x8":
        processed = clahe_luminance(pixels)
    elif method in {"Gaussian_3x3", "Median_3x3"}:
        processed = spatial_filter(pixels, method)
    else:
        processed = edge_map(pixels)
    if processed.shape != pixels.shape or processed.dtype != np.uint8:
        st.error("Processing did not preserve the source dimensions and uint8 pixel format.")
    else:
        st.session_state["lab_processed"] = (fingerprint, processed, assessment)
        cached = st.session_state["lab_processed"]

section("Source and processed image")
left, right = st.columns(2, gap="medium")
with left:
    image_panel("Original dataset image", image, f"{uid} · {image.width} × {image.height} px")
with right:
    preview = Image.fromarray(cached[1]) if cached else None
    label = f"{method} · RGB uint8" if cached else "Apply an operation to create this view."
    image_panel("Processed image", preview, label)

if cached:
    source_metrics = image_quality_metrics(np.asarray(image, dtype=np.uint8))
    result_metrics = image_quality_metrics(cached[1])
    section("Measured image properties", "Live measurements · not detector-performance claims")
    st.dataframe([{"measurement": key, "original": source_metrics[key],
                   "processed": result_metrics[key],
                   "delta": result_metrics[key] - source_metrics[key]}
                  for key in source_metrics], hide_index=True, width="stretch")
    if cached[2]:
        st.json(cached[2])
    with st.expander("Operation provenance"):
        st.markdown(
            "- Baseline, gamma, conditional AdaptiveGamma, percentile stretching, CLAHE, Gaussian and median filtering: "
            "Phase 2 notebook `02_ServeSightAI_Phase2.ipynb`, cells 11–12.\n"
            "- Gamma uses `s = 255 × (r/255)^gamma`; adaptive gamma triggers only below mean 93.004 "
            "and with at least 50% pixels below intensity 85.\n"
            "- Percentile stretch uses the Lab L channel and its 1st/99th percentiles. CLAHE uses Lab L, "
            "clip limit 2.0 and an 8×8 tile grid.\n"
            "- Canny uses the same 50/150 thresholds used for recorded Phase 2 edge-density measurements.\n"
            "These are exploratory visual operations; no detection improvement is inferred from image-quality changes."
        )
