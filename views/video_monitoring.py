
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

from components.headers import heading, section
from components.media_viewer import annotated, image_panel, jpeg_preview

from core.contracts import Mode
from core.detection import model_spec, missing_model_dependencies

from core.video_processing import (
    inspect_video,
    sample_frames,
    sampling_count
)

from services.session_service import context, pipeline


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def format_timestamp(seconds):

    seconds = int(seconds)

    hours, remaining = divmod(seconds, 3600)
    minutes, seconds = divmod(remaining, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


@st.cache_data(
    max_entries=4,
    show_spinner=False,
    scope="session"
)
def video_metadata(digest, _data, suffix, limits):

    return inspect_video(
        _data,
        suffix,
        limits
    )


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

settings, mode = context()

heading(
    "Video Monitoring",
    "Automatically analyze restaurant footage and monitor "
    "table status at selected time intervals.",
    mode
)

if mode != Mode.MODEL:
    st.error("Video monitoring requires the actual model mode.")
    st.stop()

spec, model_message = model_spec(settings)

missing = list(missing_model_dependencies())


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

section(
    "Video source",
    "Upload restaurant footage to start periodic table detection."
)

uploaded_file = st.file_uploader(
    "Upload a restaurant video",
    type=["mp4", "avi", "mov"],
    accept_multiple_files=False,
    key="restaurant_video_upload"
)

st.caption(
    "Recommended format: H.264 MP4. "
    f"Maximum file size: {settings.limits['video_mb']} MB. "
    f"Maximum duration: "
    f"{settings.limits['video_seconds'] // 60} minutes."
)

if uploaded_file is None:

    st.session_state.pop("video_monitoring_results", None)

    st.info(
        "Drag and drop a restaurant video "
        "or click Browse files."
    )

    st.stop()


video_bytes = uploaded_file.getvalue()
video_name = uploaded_file.name
video_suffix = Path(video_name).suffix.lower()
video_digest = sha256(video_bytes).hexdigest()


# --------------------------------------------------
# VIDEO INFORMATION
# --------------------------------------------------

try:

    info = video_metadata(
        video_digest,
        video_bytes,
        video_suffix,
        settings.limits
    )

except (ValueError, OSError) as error:

    st.error(str(error))
    st.stop()


duration = info.duration
fps = info.fps

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Duration",
    format_timestamp(duration)
)

col2.metric(
    "Frame rate",
    f"{fps:.1f} FPS"
)

col3.metric(
    "Resolution",
    f"{info.width} × {info.height}"
)

col4.metric(
    "File size",
    f"{len(video_bytes) / 1024**2:.1f} MB"
)


# --------------------------------------------------
# MONITORING CONTROLS
# --------------------------------------------------

section("Monitoring configuration")

left, right = st.columns(2)

with left:

    intervals = settings.sampling["intervals"]

    interval = st.selectbox(
        "Extract one screenshot every",
        intervals + ["Custom"],
        index=intervals.index(
            settings.sampling["default"]
        ),
        format_func=lambda value: (
            f"{value // 60} minute(s)"
            if isinstance(value, int)
            and value >= 60
            and value % 60 == 0
            else f"{value} seconds"
            if isinstance(value, int)
            else value
        )
    )

    if interval == "Custom":

        interval = st.number_input(
            "Interval in seconds",
            min_value=1,
            max_value=900,
            value=120,
            step=1
        )

    confidence = st.slider(
        "Detection confidence threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.01
    )


with right:

    adaptive = st.checkbox(
        "Enable Phase 4C adaptive preprocessing",
        value=False
    )

    st.caption(
        "Automatically assess each sampled frame "
        "and select the appropriate preprocessing action."
    )

    if adaptive:

        missing.extend(
            package
            for package in ("sklearn", "joblib")
            if find_spec(package) is None
        )

        st.warning(
            "Adaptive routing is exploratory and has "
            "not been independently validated on "
            "real restaurant camera footage."
        )


frame_count = sampling_count(
    info,
    interval
)

st.info(
    f"The system will analyze approximately "
    f"{frame_count} frame(s), starting at 00:00:00 "
    f"and sampling every {interval} seconds."
)

too_many_frames = (
    frame_count > settings.limits["sample_count"]
)

if too_many_frames:

    st.warning(
        "Too many frames selected. Increase the "
        "sampling interval to stay within the "
        f"{settings.limits['sample_count']}-frame limit."
    )

if spec is None:

    st.error(model_message)

if missing:

    st.error(
        "Missing model packages: "
        + ", ".join(missing)
    )


# --------------------------------------------------
# ORIGINAL VIDEO
# --------------------------------------------------

with st.expander("Preview original video", expanded=False):

    video_format = {
        ".mp4": "video/mp4",
        ".avi": "video/x-msvideo",
        ".mov": "video/quicktime"
    }.get(
        video_suffix,
        "video/mp4"
    )

    st.video(
        video_bytes,
        format=video_format
    )

    if video_suffix != ".mp4":

        st.caption(
            "Browser playback may depend on codec support."
        )


# --------------------------------------------------
# INVALIDATE OLD RESULTS
# --------------------------------------------------

run_key = (
    video_name,
    video_digest,
    interval,
    confidence,
    adaptive,
    spec
)

stored = st.session_state.get(
    "video_monitoring_results"
)

if stored and stored["key"] != run_key:

    st.session_state.pop(
        "video_monitoring_results",
        None
    )


# --------------------------------------------------
# START VIDEO ANALYSIS
# --------------------------------------------------

run_button = st.button(
    "Start Video Monitoring",
    type="primary",
    width="stretch",
    disabled=(
        too_many_frames
        or spec is None
        or bool(missing)
    )
)

if run_button:

    st.session_state.pop(
        "video_monitoring_results",
        None
    )

    progress = st.progress(
        0,
        text="Preparing the trained model..."
    )

    status_message = st.empty()

    try:

        # Load the same verified model used in Live Detection.

        engine, inference_options = pipeline(
            settings,
            mode,
            video=True,
            confidence=confidence,
            adaptive=adaptive
        )

        frames = []
        summary_rows = []
        detection_rows = []

        # Extract and analyze frames at selected timestamps.

        with closing(
            sample_frames(
                data=video_bytes,
                suffix=video_suffix,
                limits=settings.limits,
                info=info,
                interval=interval
            )
        ) as generator:

            for number, item in enumerate(
                generator,
                start=1
            ):

                frame_index, timestamp, frame = item

                timestamp_label = format_timestamp(
                    timestamp
                )

                status_message.write(
                    f"Analyzing frame {number} of "
                    f"{frame_count} at {timestamp_label}..."
                )

                # Actual YOLO inference.

                result = engine.analyze(
                    frame,
                    inference_options,
                    timestamp
                )

                counts = Counter(
                    detection.status.value
                    for detection in result.detections
                )

                occupied = counts.get(
                    "occupied",
                    0
                )

                clean = counts.get(
                    "unoccupied-clean",
                    0
                )

                dirty = counts.get(
                    "unoccupied-dirty",
                    0
                )

                total = len(result.detections)

                occupancy_rate = (
                    occupied / total * 100
                    if total > 0
                    else None
                )

                # Draw real detection bounding boxes.

                if result.detections:

                    overlay = annotated(
                        result.original,
                        result.detections,
                        settings
                    )

                else:

                    overlay = result.original

                frames.append({
                    "number": number,
                    "frame_index": frame_index,
                    "timestamp": timestamp,
                    "timestamp_label": timestamp_label,
                    "original": jpeg_preview(frame),
                    "prediction": jpeg_preview(overlay),
                    "preprocessing": result.preprocessing_label,
                    "elapsed_ms": result.elapsed_ms,
                    "occupied": occupied,
                    "clean": clean,
                    "dirty": dirty,
                    "total": total,
                    "occupancy_rate": occupancy_rate
                })

                summary_rows.append({
                    "Frame": number,
                    "Timestamp": timestamp_label,
                    "Video seconds": round(timestamp, 3),
                    "Total tables": total,
                    "Occupied": occupied,
                    "Clean": clean,
                    "Dirty": dirty,
                    "Detected occupancy (%)": (
                        round(occupancy_rate, 2)
                        if occupancy_rate is not None
                        else None
                    ),
                    "Inference time (ms)": round(
                        result.elapsed_ms,
                        2
                    ),
                    "Preprocessing": (
                        result.preprocessing_label
                    )
                })

                for detection in result.detections:

                    detection_rows.append({
                        "Frame": number,
                        "Timestamp": timestamp_label,
                        "Video seconds": round(timestamp, 3),
                        "Class ID": detection.class_id,
                        "Predicted class": detection.status.value,
                        "Confidence": round(
                            detection.confidence,
                            6
                        ),
                        "x1": detection.box.x1,
                        "y1": detection.box.y1,
                        "x2": detection.box.x2,
                        "y2": detection.box.y2
                    })

                progress.progress(
                    min(number / frame_count, 1.0),
                    text=(
                        f"Analyzed {number} "
                        f"of {frame_count} frames"
                    )
                )

        if not frames:

            raise ValueError(
                "No video frames could be extracted."
            )

        st.session_state[
            "video_monitoring_results"
        ] = {
            "key": run_key,
            "frames": frames,
            "summary": summary_rows,
            "detections": detection_rows
        }

        st.success(
            f"Video analysis completed successfully. "
            f"{len(frames)} frames analyzed."
        )

    except Exception as error:

        logging.getLogger(__name__).exception(
            "Video monitoring failed"
        )

        st.error(
            f"Video analysis failed: {error}"
        )

    finally:

        progress.empty()
        status_message.empty()


# --------------------------------------------------
# LOAD MONITORING RESULTS
# --------------------------------------------------

monitoring = st.session_state.get(
    "video_monitoring_results"
)

if not monitoring:

    st.info(
        "Click Start Video Monitoring to extract "
        "screenshots and detect restaurant tables."
    )

    st.stop()


frames = monitoring["frames"]

summary_df = pd.DataFrame(
    monitoring["summary"]
)

detection_df = pd.DataFrame(
    monitoring["detections"],
    columns=[
        "Frame",
        "Timestamp",
        "Video seconds",
        "Class ID",
        "Predicted class",
        "Confidence",
        "x1",
        "y1",
        "x2",
        "y2"
    ]
)


# --------------------------------------------------
# MONITORING DASHBOARD
# --------------------------------------------------

section("Monitoring dashboard")

latest = frames[-1]

st.caption(
    "Table counts from the latest analyzed frame: "
    + latest["timestamp_label"]
)

a, b, c, d = st.columns(4)

a.metric(
    "Total detected tables",
    latest["total"]
)

b.metric(
    "Occupied",
    latest["occupied"]
)

c.metric(
    "Available / Clean",
    latest["clean"]
)

d.metric(
    "Cleaning required",
    latest["dirty"]
)


# --------------------------------------------------
# FRAME TIMELINE
# --------------------------------------------------

section(
    "Screenshot timeline",
    "Select an analyzed timestamp to inspect its results."
)

timeline_key = (
    f"video_frame_{video_digest}_"
    f"{interval}_{confidence}_{adaptive}"
)

selected_index = st.select_slider(
    "Analyzed screenshot",
    options=list(range(len(frames))),
    format_func=lambda index: (
        frames[index]["timestamp_label"]
    ),
    key=timeline_key
)

selected = frames[selected_index]

st.caption(
    f"Screenshot {selected['number']} "
    f"of {len(frames)} · "
    f"Timestamp: {selected['timestamp_label']}"
)

original_col, prediction_col = st.columns(2)

with original_col:

    image_panel(
        "Original screenshot",
        selected["original"],
        selected["timestamp_label"]
    )

with prediction_col:

    image_panel(
        "YOLO detection",
        selected["prediction"],
        selected["preprocessing"]
    )


# --------------------------------------------------
# SELECTED FRAME STATISTICS
# --------------------------------------------------

section("Selected screenshot results")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Detected tables",
    selected["total"]
)

m2.metric(
    "Occupied",
    selected["occupied"]
)

m3.metric(
    "Clean",
    selected["clean"]
)

m4.metric(
    "Dirty",
    selected["dirty"]
)

if selected["occupancy_rate"] is not None:

    st.metric(
        "Detected occupancy rate",
        f"{selected['occupancy_rate']:.1f}%"
    )

else:

    st.info(
        "Occupancy rate is unavailable because "
        "no tables were detected in this frame."
    )

st.caption(
    f"Analysis time: {selected['elapsed_ms']:.2f} ms"
)

if selected["dirty"] > 0:

    st.warning(
        f"Cleaning required: "
        f"{selected['dirty']} table(s) predicted dirty "
        f"at {selected['timestamp_label']}."
    )

else:

    st.info(
        "No dirty tables were detected "
        "in the selected screenshot."
    )

if selected["total"] == 0:

    st.info(
        "No table detections were returned "
        "above the selected confidence threshold."
    )


# --------------------------------------------------
# TABLE STATUS OVER TIME
# --------------------------------------------------

section("Table status over time")

chart = px.line(
    summary_df,
    x="Video seconds",
    y=["Occupied", "Clean", "Dirty"],
    markers=True,
    color_discrete_map={
        "Occupied": settings.statuses[
            "occupied"
        ]["color"],
        "Clean": settings.statuses[
            "unoccupied-clean"
        ]["color"],
        "Dirty": settings.statuses[
            "unoccupied-dirty"
        ]["color"]
    }
)

chart.update_layout(
    xaxis_title="Video timestamp",
    yaxis_title="Detected table count",
    legend_title="Table status",
    hovermode="x unified",
    margin=dict(
        l=20,
        r=20,
        t=20,
        b=20
    )
)

chart.update_xaxes(
    tickmode="array",
    tickvals=summary_df["Video seconds"].tolist(),
    ticktext=summary_df["Timestamp"].tolist()
)

chart.update_yaxes(
    rangemode="tozero",
    dtick=1
)

st.plotly_chart(
    chart,
    width="stretch"
)


# --------------------------------------------------
# OCCUPANCY TREND
# --------------------------------------------------

section("Detected occupancy trend")

occupancy_chart = px.line(
    summary_df,
    x="Video seconds",
    y="Detected occupancy (%)",
    markers=True
)

occupancy_chart.update_traces(
    line_color=settings.statuses[
        "occupied"
    ]["color"],
    connectgaps=False
)

occupancy_chart.update_layout(
    xaxis_title="Video timestamp",
    yaxis_title="Detected occupancy (%)",
    margin=dict(
        l=20,
        r=20,
        t=20,
        b=20
    )
)

occupancy_chart.update_xaxes(
    tickmode="array",
    tickvals=summary_df["Video seconds"].tolist(),
    ticktext=summary_df["Timestamp"].tolist()
)

occupancy_chart.update_yaxes(
    range=[0, 100]
)

st.plotly_chart(
    occupancy_chart,
    width="stretch"
)


# --------------------------------------------------
# COMPLETE MONITORING REPORT
# --------------------------------------------------

section("Video analysis report")

st.dataframe(
    summary_df.drop(columns=["Video seconds"]),
    hide_index=True,
    width="stretch"
)

with st.expander(
    "Selected screenshot predictions"
):

    selected_detections = detection_df[
        detection_df["Frame"] == selected["number"]
    ]

    if selected_detections.empty:

        st.info(
            "No detections for this screenshot."
        )

    else:

        st.dataframe(
            selected_detections,
            hide_index=True,
            width="stretch"
        )

with st.expander(
    "All detection details"
):

    st.dataframe(
        detection_df,
        hide_index=True,
        width="stretch"
    )


# --------------------------------------------------
# DOWNLOAD RESULTS
# --------------------------------------------------

section("Export monitoring results")

download1, download2 = st.columns(2)

with download1:

    st.download_button(
        "Download monitoring summary",
        data=summary_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="video_monitoring_summary.csv",
        mime="text/csv",
        width="stretch"
    )

with download2:

    st.download_button(
        "Download detailed predictions",
        data=detection_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="video_detection_details.csv",
        mime="text/csv",
        width="stretch"
    )


# --------------------------------------------------
# DOWNLOAD SCREENSHOTS
# --------------------------------------------------

screenshot1, screenshot2 = st.columns(2)

safe_timestamp = selected[
    "timestamp_label"
].replace(":", "-")

with screenshot1:

    st.download_button(
        "Download original screenshot",
        data=selected["original"],
        file_name=(
            f"original_{safe_timestamp}.jpg"
        ),
        mime="image/jpeg",
        width="stretch"
    )

with screenshot2:

    st.download_button(
        "Download detected screenshot",
        data=selected["prediction"],
        file_name=(
            f"prediction_{safe_timestamp}.jpg"
        ),
        mime="image/jpeg",
        width="stretch"
    )


# --------------------------------------------------
# EXPORT COMPLETE ZIP REPORT
# --------------------------------------------------

if st.button(
    "Prepare complete video analysis ZIP"
):

    archive = BytesIO()

    with ZipFile(
        archive,
        "w",
        compression=ZIP_DEFLATED
    ) as zip_file:

        zip_file.writestr(
            "monitoring_summary.csv",
            summary_df.to_csv(index=False)
        )

        zip_file.writestr(
            "detection_details.csv",
            detection_df.to_csv(index=False)
        )

        for item in frames:

            timestamp_name = item[
                "timestamp_label"
            ].replace(":", "-")

            name = (
                f"frame_{item['number']:03d}_"
                f"{timestamp_name}"
            )

            zip_file.writestr(
                f"original/{name}.jpg",
                item["original"]
            )

            zip_file.writestr(
                f"predictions/{name}.jpg",
                item["prediction"]
            )

        zip_file.writestr(
            "README.txt",
            "TableSense Video Monitoring\n"
            f"Source: {video_name}\n"
            f"Sampling interval: {interval} seconds\n"
            f"Confidence: {confidence}\n"
            f"Adaptive preprocessing: {adaptive}\n"
            f"Frames analyzed: {len(frames)}\n\n"
            "Results are model predictions, not verified "
            "ground-truth observations.\n"
            "Screenshots are JPEG previews.\n"
        )

    st.session_state["video_export_zip"] = {
        "key": run_key,
        "data": archive.getvalue()
    }

export_zip = st.session_state.get(
    "video_export_zip"
)

if export_zip and export_zip["key"] == run_key:

    st.download_button(
        "Download complete video analysis ZIP",
        data=export_zip["data"],
        file_name="TableSense_Video_Analysis.zip",
        mime="application/zip",
        width="stretch"
    )


# --------------------------------------------------
# RESEARCH LIMITATIONS
# --------------------------------------------------

with st.expander("Monitoring methodology and limitations"):

    st.markdown("""
    **Processing pipeline**

    1. Validate the uploaded video using OpenCV.
    2. Read video duration and frame-rate metadata.
    3. Extract RGB frames at selected intervals.
    4. Optionally apply Phase 4C adaptive preprocessing.
    5. Run the verified trained YOLO model.
    6. Classify detected tables into three states.
    7. Aggregate predictions by video timestamp.
    8. Display charts and export monitoring results.

    **Limitations**

    - This feature analyzes uploaded video files.
    - It performs periodic detection, not continuous tracking.
    - Table counts are predictions, not verified ground truth.
    - Individual tables are not assigned persistent identities.
    - Occupancy percentages use detected tables as the denominator.
    - Events between sampled frames may be missed.
    - Adaptive routing remains an exploratory research feature.
    - Variable-frame-rate footage may have less accurate timestamps.
    """)
