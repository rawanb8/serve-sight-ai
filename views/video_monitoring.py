
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from importlib.util import find_spec

import logging
import pandas as pd
import streamlit as st
import plotly.express as px

from components.headers import heading
from components.media_viewer import (
    annotated,
    jpeg_preview,
)

from core.contracts import Mode

from core.detection import (
    model_spec,
    missing_model_dependencies,
)

from core.video_processing import (
    inspect_video,
    sample_frames,
    sampling_count,
)

from services.session_service import (
    context,
    pipeline,
)


def format_timestamp(seconds):

    seconds = int(seconds)

    hours, remaining = divmod(
        seconds, 3600
    )

    minutes, seconds = divmod(
        remaining, 60
    )

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


@st.cache_data(
    max_entries=4,
    show_spinner=False,
    scope="session",
)
def video_metadata(
    digest,
    _data,
    suffix,
    limits,
):

    return inspect_video(
        _data,
        suffix,
        limits,
    )


def display_counts(frame):

    columns = st.columns(4)

    values = [
        ("Detected", frame["total"]),
        ("Occupied", frame["occupied"]),
        ("Available", frame["clean"]),
        ("Dirty", frame["dirty"]),
    ]

    for column, (name, value) in zip(
        columns,
        values,
    ):

        column.metric(
            name,
            value,
        )


settings, mode = context()

heading(
    "Video Monitoring",
    "Inspect table status across sampled video frames.",
    mode,
)


if mode != Mode.MODEL:

    st.error(
        "Video analysis requires the trained model."
    )

    st.stop()


spec, message = model_spec(
    settings
)

missing = list(
    missing_model_dependencies()
)


controls, workspace = st.columns(
    [1, 2.4],
    gap="medium",
)


with controls:

    with st.container(border=True):

        st.markdown("#### Video source")

        uploaded = st.file_uploader(
            "Restaurant footage",
            type=["mp4", "avi", "mov"],
            key="monitoring_video_v3",
        )

        st.caption(
            f"Up to {settings.limits['video_mb']} MB · "
            f"{settings.limits['video_seconds'] // 60} minutes"
        )

        info = None

        if uploaded is not None:

            video_bytes = uploaded.getvalue()

            video_name = uploaded.name

            video_suffix = Path(
                video_name
            ).suffix.lower()

            digest = sha256(
                video_bytes
            ).hexdigest()

            try:

                info = video_metadata(
                    digest,
                    video_bytes,
                    video_suffix,
                    settings.limits,
                )

                st.write(
                    "**Duration:**",
                    format_timestamp(
                        info.duration
                    ),
                )

                st.write(
                    "**Frame rate:**",
                    f"{info.fps:.1f} FPS",
                )

                st.write(
                    "**Resolution:**",
                    f"{info.width} × {info.height}",
                )

            except Exception as error:

                st.error(str(error))


    with st.container(border=True):

        st.markdown(
            "#### Sampling settings"
        )

        intervals = list(
            settings.sampling["intervals"]
        )

        interval = st.selectbox(
            "Sampling interval",
            intervals + ["Custom"],
            index=intervals.index(
                settings.sampling["default"]
            ),
            format_func=lambda value: (
                f"{value} seconds"
                if isinstance(value, int)
                else value
            ),
        )

        if interval == "Custom":

            interval = st.number_input(
                "Interval in seconds",
                1, 900, 120,
            )

        confidence = st.slider(
            "Confidence threshold",
            0.0, 1.0, 0.20, 0.01,
        )

        adaptive = st.checkbox(
            "Adaptive preprocessing",
            value=False,
        )

        if adaptive:

            missing.extend(
                package
                for package in (
                    "sklearn",
                    "joblib",
                )
                if find_spec(package) is None
            )

        count = (
            sampling_count(
                info,
                interval,
            )
            if info
            else 0
        )

        st.metric(
            "Frames to analyze",
            count,
        )

        too_many = (
            count
            > settings.limits["sample_count"]
        )

        if too_many:

            st.warning(
                "Increase the sampling interval "
                "to remain within the frame limit."
            )

        if spec is None:

            st.error(message)

        elif missing:

            st.warning(
                "Missing packages: "
                + ", ".join(missing)
            )

        run = st.button(
            "Analyze video",
            type="primary",
            width="stretch",
            icon=":material/play_arrow:",
            disabled=(
                info is None
                or too_many
                or spec is None
                or bool(missing)
            ),
        )


if uploaded is None or info is None:

    with workspace:

        with st.container(border=True):

            st.markdown(
                "#### Video workspace"
            )

            st.info(
                "Upload restaurant footage "
                "to inspect sampled frames."
            )

    st.stop()


run_key = (
    digest,
    interval,
    confidence,
    adaptive,
    spec,
)


if run:

    progress = st.progress(
        0,
        text="Loading model...",
    )

    try:

        engine, options = pipeline(
            settings,
            mode,
            video=True,
            confidence=confidence,
            adaptive=adaptive,
        )

        frames = []
        summary = []
        detections = []

        with closing(
            sample_frames(
                data=video_bytes,
                suffix=video_suffix,
                limits=settings.limits,
                info=info,
                interval=interval,
            )
        ) as generator:

            for number, item in enumerate(
                generator,
                start=1,
            ):

                frame_index, timestamp, frame = item

                result = engine.analyze(
                    frame,
                    options,
                    timestamp,
                )

                counts = Counter(
                    detection.status.value
                    for detection in result.detections
                )

                occupied = counts.get(
                    "occupied", 0
                )

                clean = counts.get(
                    "unoccupied-clean", 0
                )

                dirty = counts.get(
                    "unoccupied-dirty", 0
                )

                total = len(
                    result.detections
                )

                occupancy = (
                    occupied / total * 100
                    if total
                    else None
                )

                label = format_timestamp(
                    timestamp
                )

                overlay = annotated(
                    result.original,
                    result.detections,
                    settings,
                )

                processed = result.processed

                if adaptive:

                    from core.adaptive import _apply_action

                    import cv2
                    import numpy as np
                    from PIL import Image

                    action = next(
                        (
                            value
                            for value in (
                                "median_3",
                                "gamma_065",
                                "none",
                            )
                            if f"action={value}"
                            in result.preprocessing_label
                        ),
                        "none",
                    )

                    bgr = cv2.cvtColor(
                        np.asarray(frame),
                        cv2.COLOR_RGB2BGR,
                    )

                    processed = Image.fromarray(
                        cv2.cvtColor(
                            _apply_action(
                                bgr,
                                action,
                            ),
                            cv2.COLOR_BGR2RGB,
                        )
                    )

                frames.append({
                    "number": number,
                    "timestamp": timestamp,
                    "label": label,
                    "original": jpeg_preview(
                        frame
                    ),
                    "processed": jpeg_preview(
                        processed
                    ),
                    "prediction": jpeg_preview(
                        overlay
                    ),
                    "occupied": occupied,
                    "clean": clean,
                    "dirty": dirty,
                    "total": total,
                    "occupancy": occupancy,
                    "elapsed": result.elapsed_ms,
                    "preprocessing": (
                        result.preprocessing_label
                    ),
                })

                summary.append({
                    "Frame": number,
                    "Timestamp": label,
                    "Seconds": timestamp,
                    "Detected": total,
                    "Occupied": occupied,
                    "Available": clean,
                    "Dirty": dirty,
                    "Occupancy (%)": occupancy,
                    "Processing time (ms)": (
                        result.elapsed_ms
                    ),
                })

                for detection in (
                    result.detections
                ):

                    detections.append({
                        "Frame": number,
                        "Timestamp": label,
                        "Class": detection.status.value,
                        "Confidence": detection.confidence,
                        "X1": detection.box.x1,
                        "Y1": detection.box.y1,
                        "X2": detection.box.x2,
                        "Y2": detection.box.y2,
                    })

                progress.progress(
                    min(number / count, 1.0),
                    text=(
                        f"Analyzed {number} "
                        f"of {count} frames"
                    ),
                )

        if not frames:

            raise ValueError(
                "No frames could be decoded."
            )

        st.session_state[
            "monitoring_result_v3"
        ] = {
            "key": run_key,
            "frames": frames,
            "summary": summary,
            "detections": detections,
        }

    except Exception as error:

        logging.getLogger(
            __name__
        ).exception(
            "Video analysis failed"
        )

        st.error(
            f"Video analysis failed: {error}"
        )

    finally:

        progress.empty()


stored = st.session_state.get(
    "monitoring_result_v3"
)

if (
    stored
    and stored["key"] != run_key
):

    stored = None


with workspace:

    if not stored:

        with st.container(border=True):

            st.markdown(
                "#### Original video"
            )

            video_format = {
                ".mp4": "video/mp4",
                ".avi": "video/x-msvideo",
                ".mov": "video/quicktime",
            }.get(
                video_suffix,
                "video/mp4",
            )

            st.video(
                video_bytes,
                format=video_format,
            )

            st.caption(
                "Configure the sampling interval "
                "and run video analysis."
            )

    else:

        frames = stored["frames"]

        summary_df = pd.DataFrame(
            stored["summary"]
        )

        detection_df = pd.DataFrame(
            stored["detections"],
            columns=[
                "Frame",
                "Timestamp",
                "Class",
                "Confidence",
                "X1",
                "Y1",
                "X2",
                "Y2",
            ],
        )

        a, b, c = st.columns(3)

        a.metric(
            "Analyzed frames",
            len(frames),
        )

        b.metric(
            "Video duration",
            format_timestamp(info.duration),
        )

        c.metric(
            "Average processing",
            (
                f"{summary_df['Processing time (ms)'].mean():.1f}"
                " ms"
            ),
        )

        inspection, trends, report, exports = (
            st.tabs([
                "Frame inspection",
                "Table status trends",
                "Monitoring report",
                "Export",
            ])
        )


        with inspection:

            selected_index = st.selectbox(
                "Sampled frame",
                range(len(frames)),
                format_func=lambda index: (
                    f"Frame {index + 1:03d} · "
                    f"{frames[index]['label']}"
                ),
                key=f"video_frame_{digest}_{interval}",
            )

            selected = frames[
                selected_index
            ]

            display_counts(
                selected
            )

            before, after = st.columns(2)

            with before:

                st.markdown("**Original frame**")

                st.image(
                    selected["original"],
                    width="stretch",
                )

            with after:

                st.markdown("**Table predictions**")

                st.image(
                    selected["prediction"],
                    width="stretch",
                )

            if selected["occupancy"] is not None:

                st.metric(
                    "Detected occupancy",
                    f"{selected['occupancy']:.1f}%",
                )

            st.caption(
                f"Timestamp: {selected['label']} · "
                f"Processing: {selected['elapsed']:.1f} ms"
            )

            if adaptive:

                with st.expander(
                    "Intermediate preprocessing"
                ):

                    st.image(
                        selected["processed"],
                        width="stretch",
                    )

                    st.write(
                        selected["preprocessing"]
                    )

            with st.expander(
                "Detection coordinates"
            ):

                selected_rows = detection_df[
                    detection_df["Frame"]
                    == selected["number"]
                ]

                st.dataframe(
                    selected_rows,
                    hide_index=True,
                    width="stretch",
                )


        with trends:

            st.markdown(
                "#### Detected table status over time"
            )

            chart = px.line(
                summary_df,
                x="Seconds",
                y=[
                    "Occupied",
                    "Available",
                    "Dirty",
                ],
                markers=True,
                color_discrete_map={
                    "Occupied": "#8A5B16",
                    "Available": "#326449",
                    "Dirty": "#9F4538",
                },
            )

            chart.update_layout(
                xaxis_title="Video time (seconds)",
                yaxis_title="Detected tables",
                legend_title=None,
                hovermode="x unified",
            )

            chart.update_yaxes(
                rangemode="tozero",
                dtick=1,
            )

            st.plotly_chart(
                chart,
                width="stretch",
            )

            st.markdown(
                "#### Detected occupancy trend"
            )

            occupancy_chart = px.line(
                summary_df,
                x="Seconds",
                y="Occupancy (%)",
                markers=True,
            )

            occupancy_chart.update_traces(
                line_color="#326449",
                connectgaps=False,
            )

            occupancy_chart.update_yaxes(
                range=[0, 100],
            )

            occupancy_chart.update_layout(
                xaxis_title="Video time (seconds)",
            )

            st.plotly_chart(
                occupancy_chart,
                width="stretch",
            )

            st.caption(
                "Occupancy is calculated from detected "
                "tables, not all physical tables."
            )


        with report:

            st.markdown(
                "#### Frame-by-frame results"
            )

            st.dataframe(
                summary_df.round(2),
                hide_index=True,
                width="stretch",
            )

            with st.expander(
                "All detection details"
            ):

                st.dataframe(
                    detection_df,
                    hide_index=True,
                    width="stretch",
                )


        with exports:

            st.markdown(
                "#### Download analysis"
            )

            st.download_button(
                "Monitoring summary",
                summary_df.to_csv(index=False),
                file_name="monitoring_summary.csv",
                mime="text/csv",
                width="stretch",
            )

            st.download_button(
                "Detection details",
                detection_df.to_csv(index=False),
                file_name="detection_details.csv",
                mime="text/csv",
                width="stretch",
            )

            st.download_button(
                "Selected original frame",
                selected["original"],
                file_name="original_frame.jpg",
                mime="image/jpeg",
                width="stretch",
            )

            st.download_button(
                "Selected predicted frame",
                selected["prediction"],
                file_name="predicted_frame.jpg",
                mime="image/jpeg",
                width="stretch",
            )

            if st.button(
                "Prepare full report ZIP",
                width="stretch",
            ):

                archive = BytesIO()

                with ZipFile(
                    archive,
                    "w",
                    ZIP_DEFLATED,
                ) as zip_file:

                    zip_file.writestr(
                        "summary.csv",
                        summary_df.to_csv(
                            index=False
                        ),
                    )

                    zip_file.writestr(
                        "detections.csv",
                        detection_df.to_csv(
                            index=False
                        ),
                    )

                    for frame in frames:

                        name = (
                            f"frame_{frame['number']:03d}.jpg"
                        )

                        zip_file.writestr(
                            f"original/{name}",
                            frame["original"],
                        )

                        zip_file.writestr(
                            f"processed/{name}",
                            frame["processed"],
                        )

                        zip_file.writestr(
                            f"predictions/{name}",
                            frame["prediction"],
                        )

                    zip_file.writestr(
                        "README.txt",
                        "ServeSight AI\n"
                        f"Sampling interval: {interval}s\n"
                        f"Confidence: {confidence}\n"
                        f"Adaptive processing: {adaptive}\n"
                        "Results are model predictions.\n",
                    )

                st.session_state[
                    "monitoring_zip_v3"
                ] = (
                    run_key,
                    archive.getvalue(),
                )

            archive = st.session_state.get(
                "monitoring_zip_v3"
            )

            if archive and archive[0] == run_key:

                st.download_button(
                    "Download complete ZIP",
                    archive[1],
                    file_name="ServeSight_AI_Video_Report.zip",
                    mime="application/zip",
                    width="stretch",
                )


with st.expander(
    "Monitoring methodology and limitations"
):

    st.markdown(
        """
The system decodes uploaded footage, extracts frames at
the selected interval, optionally applies adaptive
restoration, and executes the verified YOLO detector.

- Results represent sampled frames.
- Continuous table identity tracking is not implemented.
- Events between sampled frames may be missed.
- Counts and occupancy rates are model estimates.
- Adaptive processing remains exploratory.
        """
    )
