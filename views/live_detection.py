from collections import Counter
import json
import logging
from importlib.util import find_spec
from pathlib import Path

import streamlit as st

from components.headers import heading, section
from components.media_viewer import annotated, image_panel
from core.contracts import AnalysisSession, Mode
from core.detection import missing_model_dependencies
from services.dataset_service import (MANIFEST_RELATIVE, annotate_ground_truth,
                                     available_manifest_rows, image_and_label_paths,
                                     load_approved_manifest, load_rgb_image,
                                     read_yolo_annotations)
from services.session_service import context, pipeline
from utils.resources import resource_path, resolve_data_root


@st.cache_data(show_spinner="Loading approved dataset index…", max_entries=3)
def approved_images(path: str, modified: int, size: int):
    return load_approved_manifest(resource_path(MANIFEST_RELATIVE))


settings, mode = context()
heading("Live table detection", "Run the verified YOLO checkpoint against approved, annotated project images.", mode)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")
if root is None:
    st.error(source)
    st.stop()
if mode != Mode.MODEL:
    st.error("Live inference is disabled outside Model mode; no fixture fallback is available.")
    st.stop()

try:
    manifest_path = resource_path(MANIFEST_RELATIVE)
    data = approved_images(str(manifest_path), manifest_path.stat().st_mtime_ns,
                           manifest_path.stat().st_size)
    data = available_manifest_rows(data, root)
except (OSError, ValueError, UnicodeError) as error:
    st.error(f"Approved dataset index could not be loaded: {error}")
    st.stop()

current_uid = st.session_state.get("selected_dataset_image")
options = data["image_uid"].tolist()
default_index = options.index(current_uid) if current_uid in options else 0
selected_uid = st.selectbox("Approved dataset image", options, index=default_index,
                            format_func=lambda uid: f"{uid} · {data.loc[data.image_uid.eq(uid), 'assigned_split'].iloc[0]}",
                            key="inference_dataset_image")
row = data.loc[data["image_uid"] == selected_uid].iloc[0]
st.session_state["selected_dataset_image"] = selected_uid
try:
    image_path, label_path = image_and_label_paths(root, row)
    image = load_rgb_image(image_path)
    ground_truth = read_yolo_annotations(label_path, image.size)
except (OSError, ValueError) as error:
    st.error(f"Dataset image or ground truth could not be read: {error}")
    st.stop()

with st.expander("Inference controls", expanded=True):
    confidence = st.slider("Confidence threshold", 0.0, 1.0, 0.2, 0.01)
    adaptive = st.checkbox("Use Phase 4c adaptive preprocessing (exploratory)", value=False)
    if adaptive:
        st.warning("Adaptive routing is exploratory: its validation used synthetic corruptions and does not establish real-camera quality detection.")

config_path = settings.model["settings"]
model_config = json.loads((Path(__file__).resolve().parents[1] / config_path).read_text(encoding="utf-8"))
run_key = (selected_uid, confidence, adaptive, model_config["checkpoint_sha256"])
old_result = st.session_state.get("dataset_inference_result")
if old_result and old_result[0] != run_key:
    st.session_state.pop("dataset_inference_result")
    old_result = None

missing_runtime = list(missing_model_dependencies())
if adaptive:
    missing_runtime.extend(name for name in ("sklearn", "joblib") if find_spec(name) is None)
if missing_runtime:
    st.warning(f"Inference is unavailable until these model packages are installed: "
               f"{', '.join(missing_runtime)}. See requirements-model.txt.")
if st.button("Run actual inference", type="primary", disabled=bool(missing_runtime)):
    try:
        with st.spinner("Loading checkpoint and running inference…"):
            engine, inference_options = pipeline(settings, mode, confidence=confidence, adaptive=adaptive)
            result = engine.analyze(image, inference_options)
            session = AnalysisSession(Mode.MODEL, str(selected_uid), "dataset-image")
            st.session_state["dataset_inference_result"] = (run_key, session, result)
            st.session_state[f"latest:{mode}"] = (result.detections, session.source)
    except (OSError, ValueError) as error:
        st.error(f"Model inference could not run: {error}")
    except Exception:
        logging.getLogger(__name__).exception("Dataset model inference failed for %s", selected_uid)
        st.error("Model inference failed. See the application log for technical diagnostics.")

result = st.session_state.get("dataset_inference_result")
result = result[2] if result and result[0] == run_key else None
with st.expander("Verified source and inference configuration"):
    st.code(f"Image ID: {selected_uid}\nImage path: {image_path}\nGround-truth path: {label_path}"
            f"\nCheckpoint: {settings.model['weights']}\nImage size: 640 × 640"
            "\nConfidence: configured per run · NMS IoU: 0.70 · Max detections: 100"
            "\nClass mapping: 0 occupied, 1 unoccupied-clean, 2 unoccupied-dirty")

section("Image, annotation and prediction")
left, middle, right = st.columns(3, gap="small")
with left:
    image_panel("Dataset image", image, f"{selected_uid} · {image.width} × {image.height} px")
with middle:
    image_panel("Ground truth", annotate_ground_truth(image, ground_truth),
                f"{len(ground_truth)} annotated objects · leakage-reviewed split: {row['assigned_split']}")
with right:
    prediction_overlay = annotated(result.original, result.detections, settings) if result and result.detections else None
    image_panel("Model predictions", prediction_overlay,
                result.preprocessing_label if result else "Run inference to show actual predictions.",
                empty_title="Inference not run")

if result:
    section("Actual inference results")
    st.caption(f"Checkpoint: `models/tablesense.pt` · SHA-256: `{model_config['checkpoint_sha256']}` · "
               f"{result.prediction_state} · {result.elapsed_ms:.1f} ms")
    st.markdown("**Processing stages**")
    st.write("1. Read approved manifest entry and source image/YOLO label from the shared dataset.")
    st.write("2. Decode to RGB uint8 without resizing or altering the source.")
    if adaptive:
        st.write("3. Compute the recorded Phase 4c 25-feature image-quality vector; route via the verified quality router and frozen 0.50 gate.")
        st.write("4. Apply the router-selected `none`, 3×3 median, or gamma 0.65 operation; then YOLO letterbox/normalize at inference.")
    else:
        st.write("3. Apply final Phase 4 input policy: original image, no enhancement.")
        st.write("4. Ultralytics letterbox/normalize at 640, then YOLO inference and NMS.")
    if result.detections:
        rows = [{"class_id": item.class_id, "predicted_class": item.status.value,
                 "confidence": round(item.confidence, 6), "x1": item.box.x1, "y1": item.box.y1,
                 "x2": item.box.x2, "y2": item.box.y2} for item in result.detections]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.json({status.value: count for status, count in
                 Counter(item.status for item in result.detections).items()})
    else:
        st.info("The model returned no detections above the selected confidence threshold.")
