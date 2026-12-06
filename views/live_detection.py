
from collections import Counter
from hashlib import sha256
from io import BytesIO
from importlib.util import find_spec
from time import perf_counter

import pandas as pd
import streamlit as st

from components.headers import heading
from components.image_selector import select_image
from components.media_viewer import annotated

from core.contracts import Mode
from core.detection import (
    model_spec,
    missing_model_dependencies,
)

from services.dataset_service import (
    annotate_ground_truth,
    read_yolo_annotations,
)

from services.session_service import (
    context,
    pipeline,
)

from utils.validation import decode_image


CLASSES = (
    "occupied",
    "unoccupied-clean",
    "unoccupied-dirty",
)


def counts_for(result):

    return Counter(
        item.status.value
        for item in result.detections
    )


def image_bytes(image):

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def detection_table(result):

    return pd.DataFrame([
        {
            "Table": index,
            "Class": item.status.value,
            "Confidence": round(
                item.confidence * 100, 2
            ),
            "X1": item.box.x1,
            "Y1": item.box.y1,
            "X2": item.box.x2,
            "Y2": item.box.y2,
        }
        for index, item in enumerate(
            result.detections,
            start=1,
        )
    ], columns=[
        "Table",
        "Class",
        "Confidence",
        "X1", "Y1",
        "X2", "Y2",
    ])


def iou(first, second):

    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second

    intersection = (
        max(
            0,
            min(ax2, bx2) - max(ax1, bx1),
        )
        * max(
            0,
            min(ay2, by2) - max(ay1, by1),
        )
    )

    area_a = (
        (ax2 - ax1) * (ay2 - ay1)
    )

    area_b = (
        (bx2 - bx1) * (by2 - by1)
    )

    union = (
        area_a + area_b - intersection
    )

    return (
        intersection / union
        if union > 0
        else 0.0
    )


def evaluate_image(
    detections,
    annotations,
    threshold=0.50,
):

    matched = set()

    tp = 0
    fp = 0

    ordered = sorted(
        detections,
        key=lambda item: item.confidence,
        reverse=True,
    )

    for item in ordered:

        box = (
            item.box.x1,
            item.box.y1,
            item.box.x2,
            item.box.y2,
        )

        best_index = None
        best_iou = threshold

        for index, truth in enumerate(
            annotations
        ):

            if index in matched:

                continue

            if (
                truth["class_id"]
                != item.class_id
            ):

                continue

            overlap = iou(
                box,
                truth["box"],
            )

            if overlap >= best_iou:

                best_iou = overlap
                best_index = index

        if best_index is not None:

            matched.add(best_index)
            tp += 1

        else:

            fp += 1

    fn = len(annotations) - len(matched)

    precision = (
        tp / (tp + fp)
        if tp + fp
        else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else None
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else None
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def format_score(value):

    return (
        f"{value:.1%}"
        if value is not None
        else "N/A"
    )


settings, mode = context()

heading(
    "Live Table Detection",
    "Recognize occupied, available and dirty tables.",
    mode,
)


if mode != Mode.MODEL:

    st.error(
        "Actual model inference is required."
    )

    st.stop()


controls, workspace = st.columns(
    [1, 2.4],
    gap="medium",
)


with controls:

    with st.container(border=True):

        st.markdown("#### Image source")

        source = st.radio(
            "Input type",
            [
                "Dataset image",
                "Upload image",
            ],
        )

        annotations = None
        image = None
        uid = None

        if source == "Dataset image":

            row, image, image_path, label_path = (
                select_image("live_detection_v3")
            )

            uid = str(
                row["image_uid"]
            )

            try:

                annotations = read_yolo_annotations(
                    label_path,
                    image.size,
                )

            except Exception as error:

                st.error(
                    f"Annotations unavailable: {error}"
                )

                st.stop()

        else:

            uploaded = st.file_uploader(
                "Restaurant image",
                type=[
                    "jpg",
                    "jpeg",
                    "png",
                ],
                key="live_image_upload",
            )

            st.caption(
                f"Maximum size: "
                f"{settings.limits['image_mb']} MB"
            )

            if uploaded is not None:

                try:

                    data = uploaded.getvalue()

                    image = decode_image(
                        data,
                        settings.limits["image_mb"]
                        * 1024 * 1024,
                        settings.limits["image_pixels"],
                    )

                    uid = sha256(
                        data
                    ).hexdigest()

                    st.caption(
                        f"{image.width} × "
                        f"{image.height} px"
                    )

                except Exception as error:

                    st.error(
                        f"Invalid image: {error}"
                    )

                    image = None


    with st.container(border=True):

        st.markdown("#### Detection settings")

        input_policy = st.radio(
            "Preprocessing policy",
            [
                "Original",
                "Adaptive",
                "Compare both",
            ],
        )

        confidence = st.slider(
            "Confidence threshold",
            0.0, 1.0, 0.20, 0.01,
        )

        with st.expander(
            "Model configuration"
        ):

            st.write(
                "Model: verified YOLO checkpoint"
            )

            st.write(
                "Input size: 640"
            )

            st.write(
                "NMS IoU: 0.70"
            )

            st.write(
                "Maximum detections: 100"
            )

        spec, message = model_spec(
            settings
        )

        missing = list(
            missing_model_dependencies()
        )

        if input_policy != "Original":

            missing.extend(
                name
                for name in (
                    "sklearn",
                    "joblib",
                )
                if find_spec(name) is None
            )

        if spec is None:

            st.error(message)

        elif missing:

            st.warning(
                "Missing runtime packages: "
                + ", ".join(missing)
            )

        else:

            st.caption(
                "Model configuration available."
            )

        run = st.button(
            "Run detection",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            disabled=(
                image is None
                or spec is None
                or bool(missing)
            ),
        )


if image is None:

    with workspace:

        st.info(
            "Select or upload an image to begin."
        )

    st.stop()


fingerprint = (
    source,
    uid,
    confidence,
    input_policy,
    spec,
)


if run:

    try:

        outputs = {}

        policies = (
            ["Original", "Adaptive"]
            if input_policy == "Compare both"
            else [input_policy]
        )

        with st.spinner(
            "Running actual YOLO inference..."
        ):

            start = perf_counter()

            for name in policies:

                engine, options = pipeline(
                    settings,
                    mode,
                    confidence=confidence,
                    adaptive=(
                        name == "Adaptive"
                    ),
                )

                prepared = (
                    engine.preprocessor.prepare(
                        image
                    )
                )

                inference_start = perf_counter()

                detections = (
                    engine.detector.predict(
                        prepared,
                        options,
                        image.size,
                        None,
                    )
                )

                inference_ms = (
                    perf_counter()
                    - inference_start
                ) * 1000

                from core.contracts import (
                    ImageAnalysis,
                )

                result = ImageAnalysis(
                    original=image,
                    processed=prepared.inference,
                    detections=tuple(detections),
                    elapsed_ms=inference_ms,
                    prediction_state="Model inference",
                    preprocessing_label=prepared.label,
                )

                outputs[name] = {
                    "result": result,
                    "processed": prepared.inference,
                }

            total_ms = (
                perf_counter() - start
            ) * 1000

        st.session_state[
            "live_result_v3"
        ] = {
            "fingerprint": fingerprint,
            "outputs": outputs,
            "total_ms": total_ms,
        }

    except Exception as error:

        st.error(
            f"Inference failed: {error}"
        )


stored = st.session_state.get(
    "live_result_v3"
)

if (
    stored
    and stored["fingerprint"] != fingerprint
):

    stored = None


with workspace:

    if not stored:

        with st.container(border=True):

            st.markdown("#### Input preview")

            st.image(
                image,
                width="stretch",
            )

            st.caption(
                "Run detection to generate predictions."
            )

            if annotations is not None:

                with st.expander(
                    "Ground-truth annotations"
                ):

                    st.image(
                        annotate_ground_truth(
                            image,
                            annotations,
                        ),
                        width="stretch",
                    )

    else:

        outputs = stored["outputs"]

        predictions_tab, stages_tab, metrics_tab, details_tab = (
            st.tabs([
                "Predictions",
                "Processing stages",
                "Measurements",
                "Detection details",
            ])
        )


        with predictions_tab:

            columns = st.columns(
                len(outputs)
            )

            for column, (name, item) in zip(
                columns,
                outputs.items(),
            ):

                result = item["result"]

                counts = counts_for(
                    result
                )

                with column:

                    with st.container(border=True):

                        st.markdown(
                            f"#### {name} predictions"
                        )

                        overlay = annotated(
                            image,
                            result.detections,
                            settings,
                        )

                        st.image(
                            overlay,
                            width="stretch",
                        )

                        st.metric(
                            "Detected tables",
                            len(result.detections),
                        )

                        for status in CLASSES:

                            style = (
                                settings.statuses[status]
                            )

                            st.html(
                                f"""
                                <div style="
                                    display:flex;
                                    justify-content:space-between;
                                    background:{style['background']};
                                    border-left:3px solid {style['color']};
                                    padding:10px 12px;
                                    border-radius:7px;
                                    margin-bottom:6px;
                                    color:#222920;
                                ">
                                    <span>{style['label']}</span>
                                    <strong>{counts.get(status, 0)}</strong>
                                </div>
                                """
                            )

                        st.caption(
                            f"Inference: "
                            f"{result.elapsed_ms:.1f} ms"
                        )

                        st.download_button(
                            "Download predictions",
                            image_bytes(overlay),
                            file_name=(
                                f"{name.lower()}_predictions.png"
                            ),
                            mime="image/png",
                            key=f"download_{name}",
                            width="stretch",
                        )

            if annotations is not None:

                with st.expander(
                    "Compare with ground truth"
                ):

                    st.image(
                        annotate_ground_truth(
                            image,
                            annotations,
                        ),
                        width="stretch",
                    )

                    st.caption(
                        f"{len(annotations)} annotated tables"
                    )


        with stages_tab:

            for name, item in (
                outputs.items()
            ):

                result = item["result"]

                with st.container(border=True):

                    st.markdown(
                        f"#### {name} pipeline"
                    )

                    a, b, c = st.columns(3)

                    a.image(
                        image,
                        width="stretch",
                        caption="1. Original",
                    )

                    b.image(
                        item["processed"],
                        width="stretch",
                        caption="2. Detector input",
                    )

                    c.image(
                        annotated(
                            image,
                            result.detections,
                            settings,
                        ),
                        width="stretch",
                        caption="3. Predictions",
                    )

                    st.write(
                        result.preprocessing_label
                    )

                    st.caption(
                        "The detector subsequently performs "
                        "its internal input resizing, "
                        "normalization, inference and NMS."
                    )


        with metrics_tab:

            comparison = []

            for name, item in (
                outputs.items()
            ):

                result = item["result"]

                counts = counts_for(
                    result
                )

                row = {
                    "Policy": name,
                    "Detected tables": len(
                        result.detections
                    ),
                    "Occupied": counts.get(
                        "occupied", 0
                    ),
                    "Available": counts.get(
                        "unoccupied-clean", 0
                    ),
                    "Dirty": counts.get(
                        "unoccupied-dirty", 0
                    ),
                    "Inference (ms)": round(
                        result.elapsed_ms, 2
                    ),
                }

                if annotations is not None:

                    evaluation = evaluate_image(
                        result.detections,
                        annotations,
                    )

                    row.update({
                        "TP": evaluation["TP"],
                        "FP": evaluation["FP"],
                        "FN": evaluation["FN"],
                        "Precision": format_score(
                            evaluation["Precision"]
                        ),
                        "Recall": format_score(
                            evaluation["Recall"]
                        ),
                        "F1": format_score(
                            evaluation["F1"]
                        ),
                    })

                comparison.append(
                    row
                )

            comparison_df = pd.DataFrame(
                comparison
            )

            st.dataframe(
                comparison_df,
                hide_index=True,
                width="stretch",
            )

            st.caption(
                f"Total execution time: "
                f"{stored['total_ms']:.1f} ms"
            )

            if annotations is not None:

                st.caption(
                    "Per-image measurements use greedy, "
                    "confidence-ordered, class-aware "
                    "one-to-one matching at IoU ≥ 0.50. "
                    "These are not dataset-level mAP results."
                )

            else:

                st.caption(
                    "Ground truth is unavailable for "
                    "uploaded images. Accuracy cannot "
                    "be measured automatically."
                )

            st.download_button(
                "Export comparison",
                comparison_df.to_csv(
                    index=False
                ),
                file_name="detection_comparison.csv",
                mime="text/csv",
            )


        with details_tab:

            for name, item in (
                outputs.items()
            ):

                st.markdown(
                    f"#### {name}"
                )

                table = detection_table(
                    item["result"]
                )

                if table.empty:

                    st.caption(
                        "No predictions above "
                        "the selected threshold."
                    )

                else:

                    st.dataframe(
                        table,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "Confidence": (
                                st.column_config.NumberColumn(
                                    "Confidence (%)",
                                    format="%.2f",
                                )
                            )
                        },
                    )

                    st.download_button(
                        "Export bounding boxes",
                        table.to_csv(
                            index=False
                        ),
                        file_name=(
                            f"{name.lower()}_detections.csv"
                        ),
                        mime="text/csv",
                        key=f"csv_{name}",
                    )


if annotations is None:

    st.caption(
        "External image · Predictions are unverified."
    )


with st.expander(
    "Methodology and limitations"
):

    st.write(
        "Original mode uses the final Phase 4 "
        "unmodified image policy."
    )

    st.write(
        "Adaptive mode uses the frozen Phase 4c "
        "quality router before the same YOLO detector."
    )

    st.write(
        "Both modes preserve the original image "
        "coordinates and use the same configured "
        "confidence threshold."
    )

    st.write(
        "Adaptive routing was evaluated using "
        "synthetic corruption conditions. Its "
        "generalization to external restaurant "
        "images remains unverified."
    )
