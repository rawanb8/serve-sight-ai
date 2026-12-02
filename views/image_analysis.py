from collections import Counter
from hashlib import sha256
from io import BytesIO
import logging

import streamlit as st

from components.empty_states import empty
from components.headers import heading, section
from components.inputs import clear_upload, pick, upload
from components.media_viewer import annotated, image_panel
from components.metrics import metrics, table_metrics
from components.results import export_predictions, prediction_table
from core.contracts import AnalysisSession, Mode
from core.detection import model_spec
from services.csv_service import prediction_rows
from services.demo_service import IMAGE
from services.session_service import context, pipeline, remember, save
from utils.validation import decode_image


@st.cache_data(max_entries=3, show_spinner=False, scope="session")
def decoded(data, byte_limit, pixel_limit):
    return decode_image(data, byte_limit, pixel_limit)


def reset():
    st.session_state.pop("image_result", None)
    clear_upload("image_upload")


settings, mode = context()
heading("Image analysis", "Compare the source image, preprocessing, and table detections in a single workspace.", mode)
sources = ["Example schematic", "Upload image"] if mode == Mode.DEMO and IMAGE.is_file() else ["Upload image"]
setup, workspace = st.columns([1, 3], gap="medium")
source_spec, model_message = model_spec(settings) if mode == Mode.MODEL else (None, "")
with setup, st.container(border=True, key="card_image_source"):
    section("Image source", "Start with a dining-room image.")
    source = pick("Input", sources, f"image_source:{mode}")
    sample = source == "Example schematic"
    if sample:
        try:
            media = (IMAGE.name, IMAGE.read_bytes())
        except OSError:
            media = None
            st.warning("The example image is unavailable.")
        st.caption("Annotated schematic · simulated table states and fixture scores.")
    else:
        media = upload("Choose JPG, JPEG or PNG", ["jpg", "jpeg", "png"], "image_upload",
                       settings.limits["image_mb"])
    confidence = None
    with st.expander("Analysis settings"):
        if source_spec:
            key = f"image_confidence:{source_spec.confidence}"
            confidence = st.slider("Confidence threshold", 0., 1., step=.01,
                                   key=remember(key, float(source_spec.confidence)),
                                   on_change=save, args=(key,))
        else:
            st.caption("Confidence threshold becomes available with a configured model.")
        st.caption("Preprocessing · RGB decoding only. Final research pipeline pending.")
    image = None
    if media:
        try:
            image = decoded(media[1], settings.limits["image_mb"] * 1024**2, settings.limits["image_pixels"])
            st.caption(media[0])
        except ValueError as error:
            st.error(str(error))
    fingerprint = (mode, sample, media[0], sha256(media[1]).digest(), confidence, source_spec) if image else None
    previous = st.session_state.get("image_result")
    if previous and (fingerprint is None or previous[0] != fingerprint):
        st.session_state.pop("image_result")
        previous = None
    run = st.button("Analyze image", type="primary", width="stretch",
                    disabled=image is None or (mode == Mode.MODEL and source_spec is None))
    st.button("Reset analysis", width="stretch", on_click=reset, disabled=not (media or previous))
    if mode == Mode.MODEL and not source_spec:
        st.info(model_message)

if run:
    try:
        with st.spinner("Analyzing image…"):
            engine, options = pipeline(settings, mode, fixture=sample, confidence=confidence)
            result = engine.analyze(image, options)
            session = AnalysisSession(mode, media[0], "image", simulated=sample)
            st.session_state.image_result = previous = (fingerprint, session, result)
            if mode == Mode.MODEL:
                st.session_state[f"latest:{mode}"] = (result.detections, session.source)
    except ValueError as error:
        workspace.error(str(error))
    except Exception:
        logging.getLogger(__name__).exception("Image analysis failed")
        workspace.error("Image analysis failed. Check the model and the selected input.")

with workspace:
    section("Image comparison")
    original, processed, detection = st.columns(3, gap="small")
    result = previous[2] if previous else None
    overlay = annotated(result.original, result.detections, settings) if result and result.detections else None
    with original:
        original_caption = f"{image.width} × {image.height} px" if image else "Select a source image."
        image_panel("Original", image, original_caption, empty_title="Awaiting an image")
    with processed:
        image_panel("Preprocessed", result.processed if result else None,
                    result.preprocessing_label if result else "Run the analysis to see the decoded image.")
    with detection:
        message = result.prediction_state if result else None
        if result and mode == Mode.MODEL and not result.detections:
            message = "No detections met the configured threshold."
        image_panel("Detection overlay", overlay, message)
    if image:
        with st.expander("Inspect at full width"):
            panel = st.radio("View", ("Original", "Preprocessed", "Detection overlay"), horizontal=True)
            chosen = {"Original": image, "Preprocessed": result.processed if result else None,
                      "Detection overlay": overlay}[panel]
            if chosen is not None:
                st.image(chosen, width="stretch")
            else:
                empty("No image in this view", "Run the analysis or switch to the original image.", compact=True)
    if result:
        _, session, result = previous
        section("Detection results")
        if session.simulated:
            st.caption("Simulated fixture · confidence values are authored scores. "
                       f"Pipeline time {result.elapsed_ms:.2f} ms.")
        else:
            st.caption(f"{result.prediction_state} · Pipeline time {result.elapsed_ms:.2f} ms.")
        if result.detections or mode == Mode.MODEL:
            metrics(table_metrics(settings, Counter(item.status for item in result.detections)))
        rows = prediction_rows(session, result.detections, result.prediction_state)
        prediction_table(settings, rows, "image")
        export_predictions(rows, session)
        if overlay:
            buffer = BytesIO()
            overlay.save(buffer, format="PNG")
            st.download_button("Download annotated PNG", buffer.getvalue(),
                               f"{session.mode}-image-{session.session_id}.png", "image/png", on_click="ignore")
