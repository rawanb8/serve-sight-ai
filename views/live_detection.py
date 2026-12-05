
from collections import Counter
import json
import logging
import hashlib
from io import BytesIO
from PIL import Image, ImageOps
from importlib.util import find_spec
from pathlib import Path

import streamlit as st

from components.headers import heading, section
from components.media_viewer import annotated, image_panel
from core.contracts import AnalysisSession, Mode
from core.detection import missing_model_dependencies
from services.dataset_service import (
    MANIFEST_RELATIVE,
    annotate_ground_truth,
    available_manifest_rows,
    image_and_label_paths,
    load_approved_manifest,
    load_rgb_image,
    read_yolo_annotations
)
from services.session_service import context, pipeline
from utils.resources import resource_path, resolve_data_root


@st.cache_data(show_spinner="Loading approved dataset index…", max_entries=3)
def approved_images(path: str, modified: int, size: int):
    return load_approved_manifest(resource_path(MANIFEST_RELATIVE))


settings, mode = context()

heading(
    "Live table detection",
    "Run the verified YOLO checkpoint against dataset or uploaded images.",
    mode
)

if mode != Mode.MODEL:
    st.error(
        "Live inference is disabled outside Model mode; "
        "no fixture fallback is available."
    )
    st.stop()


# IMAGE SOURCE SELECTION

image_source = st.radio(
    "Choose image source",
    ["Dataset image", "Upload your own image"],
    horizontal=True
)

is_upload = image_source == "Upload your own image"


# OPTION 1: UPLOAD YOUR OWN IMAGE

if is_upload:

    uploaded_file = st.file_uploader(
        "Upload a restaurant image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False
    )

    st.caption(
        "External images are processed locally using "
        "the trained YOLO model."
    )

    if uploaded_file is None:
        st.info("Upload an image to start table detection.")
        st.stop()

    try:
        image_bytes = uploaded_file.getvalue()

        with Image.open(BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")

        selected_uid = hashlib.sha256(image_bytes).hexdigest()

        ground_truth = None
        image_path = uploaded_file.name
        label_path = None
        source_type = "uploaded-image"

    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Invalid image. Please upload a valid image file.")
        st.stop()


# OPTION 2: APPROVED DATASET IMAGE

else:

    root, source = resolve_data_root()
    st.caption(f"Resource source: {source}")

    if root is None:
        st.error(source)
        st.stop()

    try:
        manifest_path = resource_path(MANIFEST_RELATIVE)

        data = approved_images(
            str(manifest_path),
            manifest_path.stat().st_mtime_ns,
            manifest_path.stat().st_size
        )

        data = available_manifest_rows(data, root)

    except (OSError, ValueError, UnicodeError) as error:
        st.error(f"Approved dataset index could not be loaded: {error}")
        st.stop()

    current_uid = st.session_state.get("selected_dataset_image")
    options = data["image_uid"].tolist()

    if not options:
        st.warning("No approved dataset images are available.")
        st.stop()

    default_index = (
        options.index(current_uid)
        if current_uid in options else 0
    )

    selected_uid = st.selectbox(
        "Approved dataset image",
        options,
        index=default_index,
        format_func=lambda uid: (
            f"{uid} · "
            f"{data.loc[data.image_uid.eq(uid), 'assigned_split'].iloc[0]}"
        ),
        key="inference_dataset_image"
    )

    row = data.loc[data["image_uid"] == selected_uid].iloc[0]

    st.session_state["selected_dataset_image"] = selected_uid

    try:
        image_path, label_path = image_and_label_paths(root, row)

        image = load_rgb_image(image_path)

        ground_truth = read_yolo_annotations(
            label_path,
            image.size
        )

        source_type = "dataset-image"

    except (OSError, ValueError) as error:
        st.error(f"Dataset image or ground truth could not be read: {error}")
        st.stop()


# SHARED INFERENCE CONTROLS

with st.expander("Inference controls", expanded=True):

    confidence = st.slider(
        "Confidence threshold",
        0.0,
        1.0,
        0.2,
        0.01
    )

    adaptive = st.checkbox(
        "Use Phase 4c adaptive preprocessing (exploratory)",
        value=False
    )

    if adaptive:
        st.warning(
            "Adaptive routing is exploratory: its validation "
            "used synthetic corruptions and does not establish "
            "real-camera quality detection."
        )


# MODEL CONFIGURATION

config_path = settings.model["settings"]

model_config = json.loads(
    (
        Path(__file__).resolve().parents[1] / config_path
    ).read_text(encoding="utf-8")
)

run_key = (
    source_type,
    selected_uid,
    confidence,
    adaptive,
    model_config["checkpoint_sha256"]
)

old_result = st.session_state.get("dataset_inference_result")

if old_result and old_result[0] != run_key:
    st.session_state.pop("dataset_inference_result")
    old_result = None


# CHECK MODEL DEPENDENCIES

missing_runtime = list(missing_model_dependencies())

if adaptive:
    missing_runtime.extend(
        name for name in ("sklearn", "joblib")
        if find_spec(name) is None
    )

if missing_runtime:
    st.warning(
        "Inference is unavailable until these model packages "
        f"are installed: {', '.join(missing_runtime)}. "
        "See requirements-model.txt."
    )


# RUN ACTUAL YOLO INFERENCE

if st.button(
    "Run actual inference",
    type="primary",
    disabled=bool(missing_runtime)
):

    st.session_state.pop("dataset_inference_result", None)

    try:
        with st.spinner("Loading checkpoint and running inference…"):

            engine, inference_options = pipeline(
                settings,
                mode,
                confidence=confidence,
                adaptive=adaptive
            )

            result = engine.analyze(
                image,
                inference_options
            )

            session = AnalysisSession(
                Mode.MODEL,
                str(selected_uid),
                source_type
            )

            st.session_state["dataset_inference_result"] = (
                run_key,
                session,
                result
            )

            st.session_state[f"latest:{mode}"] = (
                result.detections,
                session.source
            )

    except (OSError, ValueError) as error:
        st.error(f"Model inference could not run: {error}")

    except Exception:
        logging.getLogger(__name__).exception(
            "Model inference failed for %s",
            selected_uid
        )

        st.error(
            "Model inference failed. "
            "See the application log for technical diagnostics."
        )


# RETRIEVE CURRENT RESULT

stored_result = st.session_state.get("dataset_inference_result")

result = (
    stored_result[2]
    if stored_result and stored_result[0] == run_key
    else None
)


# SOURCE AND CONFIGURATION INFORMATION

with st.expander("Source and inference configuration"):

    st.code(
        f"Image source: {source_type}"
        f"\nImage ID: {selected_uid}"
        f"\nImage path: {image_path}"
        f"\nGround-truth path: {label_path}"
        f"\nCheckpoint: {settings.model['weights']}"
        "\nInference image size: 640 × 640"
        "\nConfidence: configured per run"
        "\nNMS IoU: 0.70"
        "\nMax detections: 100"
        "\nClass mapping:"
        "\n0 occupied"
        "\n1 unoccupied-clean"
        "\n2 unoccupied-dirty"
    )


# PREDICTION IMAGE

prediction_overlay = None

if result is not None:
    if result.detections:
        prediction_overlay = annotated(
            result.original,
            result.detections,
            settings
        )
    else:
        prediction_overlay = result.original

prediction_caption = (
    result.preprocessing_label
    if result is not None
    else "Run inference to show actual predictions."
)


# DISPLAY UPLOADED IMAGE RESULTS

if is_upload:

    section("Original image and model prediction")

    left, right = st.columns(2, gap="small")

    with left:
        image_panel(
            "Uploaded image",
            image,
            f"{image_path} · {image.width} × {image.height} px"
        )

    with right:
        image_panel(
            "Model predictions",
            prediction_overlay,
            prediction_caption,
            empty_title="Inference not run"
        )

    st.info(
        "This is an external image. Ground-truth annotations "
        "are unavailable, so accuracy cannot be calculated "
        "automatically."
    )


# DISPLAY DATASET IMAGE RESULTS

else:

    section("Image, annotation and prediction")

    left, middle, right = st.columns(3, gap="small")

    with left:
        image_panel(
            "Dataset image",
            image,
            f"{selected_uid} · {image.width} × {image.height} px"
        )

    with middle:
        image_panel(
            "Ground truth",
            annotate_ground_truth(image, ground_truth),
            f"{len(ground_truth)} annotated objects · "
            f"leakage-reviewed split: {row['assigned_split']}"
        )

    with right:
        image_panel(
            "Model predictions",
            prediction_overlay,
            prediction_caption,
            empty_title="Inference not run"
        )


# ACTUAL INFERENCE RESULTS

if result is not None:

    section("Actual inference results")

    st.caption(
        f"Checkpoint: `models/tablesense.pt` · "
        f"SHA-256: `{model_config['checkpoint_sha256']}` · "
        f"{result.prediction_state} · "
        f"{result.elapsed_ms:.1f} ms"
    )

    counts = Counter(
        item.status.value
        for item in result.detections
    )

    total, occupied, clean, dirty = st.columns(4)

    total.metric(
        "Total tables",
        len(result.detections)
    )

    occupied.metric(
        "Occupied",
        counts.get("occupied", 0)
    )

    clean.metric(
        "Unoccupied-clean",
        counts.get("unoccupied-clean", 0)
    )

    dirty.metric(
        "Unoccupied-dirty",
        counts.get("unoccupied-dirty", 0)
    )

    st.markdown("**Processing stages**")

    if is_upload:
        st.write("1. Read the uploaded restaurant image.")
        st.write("2. Correct orientation and convert to RGB.")
    else:
        st.write(
            "1. Read approved manifest entry and source "
            "image/YOLO label from the shared dataset."
        )
        st.write(
            "2. Decode to RGB uint8 without resizing "
            "or altering the source."
        )

    if adaptive:

        st.write(
            "3. Compute the Phase 4c 25-feature image-quality "
            "vector; route via the verified quality router "
            "and frozen 0.50 gate."
        )

        st.write(
            "4. Apply the router-selected none, 3×3 median, "
            "or gamma 0.65 operation; then YOLO "
            "letterbox/normalize at inference."
        )

    else:

        st.write(
            "3. Apply final Phase 4 input policy: "
            "no image enhancement."
        )

        st.write(
            "4. Ultralytics letterbox/normalize at 640, "
            "then YOLO inference and NMS."
        )

    if result.detections:

        rows = [
            {
                "class_id": item.class_id,
                "predicted_class": item.status.value,
                "confidence": round(item.confidence, 6),
                "x1": item.box.x1,
                "y1": item.box.y1,
                "x2": item.box.x2,
                "y2": item.box.y2
            }
            for item in result.detections
        ]

        st.dataframe(
            rows,
            hide_index=True,
            width="stretch"
        )

        st.json({
            "occupied": counts.get("occupied", 0),
            "unoccupied-clean": counts.get("unoccupied-clean", 0),
            "unoccupied-dirty": counts.get("unoccupied-dirty", 0)
        })

    else:
        st.info(
            "The model returned no detections above "
            "the selected confidence threshold."
        )
