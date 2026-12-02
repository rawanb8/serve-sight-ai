from collections import Counter
from contextlib import closing
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
import logging

import pandas as pd
import streamlit as st
from PIL import Image
from io import BytesIO

from components.empty_states import empty
from components.headers import heading, section
from components.inputs import clear_upload, pick, upload
from components.media_viewer import annotated, image_panel, jpeg_preview, panel_title
from components.metrics import metrics, table_metrics
from components.results import export_predictions, prediction_table
from core.contracts import AnalysisSession, Mode, VideoFrameAnalysis
from core.detection import model_spec
from core.tracking import NoTracker
from core.video_processing import inspect_video, sample_frames, sampling_count
from services.csv_service import prediction_rows
from services.demo_service import FixtureTracker, VIDEO
from services.history_service import History
from services.session_service import context, history, pipeline, remember, save
from utils.formatting import playback_time


@st.cache_data(max_entries=6, show_spinner=False, scope="session")
def metadata(digest, _data, suffix, limits):
    return inspect_video(_data, suffix, limits)


def reset():
    st.session_state.pop("video_result", None)
    st.session_state.pop("video_frame", None)
    clear_upload("video_upload")


def move(offset, key):
    st.session_state[key] += offset
    st.session_state.video_frame = st.session_state[key]


def change_frame(key):
    st.session_state.video_frame = st.session_state[key]


settings, mode = context()
heading("Video monitoring", "Sample dining-room footage and inspect table activity frame by frame.", mode)
sources = ["Example video", "Upload video"] if mode == Mode.DEMO and VIDEO.is_file() else ["Upload video"]
spec, model_message = model_spec(settings) if mode == Mode.MODEL else (None, "")
setup, workspace = st.columns([1, 3], gap="medium")
with setup, st.container(border=True, key="card_video_source"):
    section("Video source", "Choose footage and set the sampling interval.")
    source = pick("Input", sources, f"video_source:{mode}")
    sample = source == "Example video"
    if sample:
        try:
            media = VIDEO.name, VIDEO.read_bytes()
        except OSError:
            media = None
            st.warning("The example video is unavailable.")
        st.caption("20-second schematic · simulated table states and fixed IDs.")
    else:
        media = upload("Choose MP4, AVI or MOV", ["mp4", "avi", "mov"], "video_upload",
                       settings.limits["video_mb"])
        st.caption("H.264 MP4 plays in most browsers.")
    intervals = settings.sampling["intervals"]
    interval_key = f"video_interval:{settings.sampling['default']}"
    interval = st.selectbox("Sampling interval", [*intervals, "Custom"],
                            key=remember(interval_key, settings.sampling["default"]),
                            on_change=save, args=(interval_key,),
                            format_func=lambda value: f"{value} second{'s' if value != 1 else ''}"
                            if isinstance(value, int) else value)
    if interval == "Custom":
        interval = st.number_input("Custom interval (seconds)", min_value=.25, max_value=900., step=.25,
                                   key=remember("custom_interval", 2.5),
                                   on_change=save, args=("custom_interval",))
    info = None
    digest = sha256(media[1]).digest() if media else None
    suffix = Path(media[0]).suffix.lower() if media else ""
    if media:
        try:
            info = metadata(digest, media[1], suffix, settings.limits)
        except ValueError as error:
            st.error(str(error))
    count = sampling_count(info, interval) if info else 0
    if info:
        st.caption(f"{media[0]} · {playback_time(info.duration)} · {info.fps:g} fps · "
                   f"{info.width} × {info.height} px · {len(media[1]) / 1024**2:.2f} MB")
        st.caption(f"{count} sampled frame{'s' if count != 1 else ''} estimated "
                   f"· limit {settings.limits['sample_count']}")
        if count > settings.limits["sample_count"]:
            st.warning("Increase the interval to stay within the frame limit.")
    fingerprint = (mode, sample, media[0], digest, interval, spec) if info else None
    previous = st.session_state.get("video_result")
    if previous and (fingerprint is None or previous[0] != fingerprint):
        st.session_state.pop("video_result")
        previous = None
    run = st.button("Start analysis", type="primary", width="stretch",
                    disabled=not info or count > settings.limits["sample_count"]
                    or (mode == Mode.MODEL and spec is None))
    st.button("Reset analysis", on_click=reset, width="stretch", disabled=not (media or previous))
    if mode == Mode.MODEL and spec is None:
        st.info(model_message)

if run:
    progress = workspace.progress(0, text="Starting analysis")
    try:
        engine, options = pipeline(settings, mode, fixture=sample, video=True)
        session = AnalysisSession(mode, media[0], "video", simulated=sample)
        tracker = FixtureTracker(session.started - timedelta(seconds=info.duration)) if sample else NoTracker()
        frames, observations = [], []
        with closing(sample_frames(data=media[1], suffix=suffix, limits=settings.limits,
                                   info=info, interval=interval)) as generator:
            for index, timestamp, frame in generator:
                result = engine.analyze(frame, options, timestamp)
                frames.append(VideoFrameAnalysis(index, timestamp, jpeg_preview(frame),
                                                 result.detections, result.prediction_state))
                observations.append(tracker.observe(result.detections, timestamp, session.session_id))
                progress.progress(len(frames) / count, text=f"Analyzed {len(frames)} of {count} frames")
        ledger = history()
        clip_history = History(settings.alerts["video_confirmations"])
        for batch in observations:
            clip_history.observe_batch(batch)
            ledger.observe_batch(batch)
        transitions = tuple(clip_history.transitions)
        st.session_state.video_result = previous = (fingerprint, session, tuple(frames), transitions)
        st.session_state.video_frame = 0
        if mode == Mode.MODEL:
            st.session_state[f"latest:{mode}"] = (frames[-1].detections, session.source)
    except ValueError as error:
        workspace.error(str(error))
    except Exception:
        logging.getLogger(__name__).exception("Video analysis failed")
        workspace.error("Video analysis could not finish. Try a shorter H.264 MP4.")
    finally:
        progress.empty()

with workspace:
    section("Monitoring workspace")
    player_column, frame_column, overlay_column = st.columns(3, gap="small")
    with player_column, st.container(border=True, key="card_video_player"):
        panel_title("Original video")
        if info:
            st.video(media[1], format={".mp4": "video/mp4", ".avi": "video/x-msvideo",
                                      ".mov": "video/quicktime"}[suffix])
            if suffix != ".mp4":
                st.caption("Playback depends on browser codec support.")
            else:
                st.caption(f"Duration {playback_time(info.duration)}")
        else:
            empty("Awaiting footage", "Choose a source video to preview it here.", compact=True)
    if not previous:
        with frame_column:
            image_panel("Sampled frame", caption="Start analysis to extract frames.")
        with overlay_column:
            image_panel("Detection overlay", caption="Fixture overlays are available for the schematic.")
        st.stop()

    _, session, frames, transitions = previous
    widget = f"video_index:{session.session_id}"
    st.session_state.setdefault(widget, st.session_state.get("video_frame", 0))
    index = st.session_state[widget]
    chosen = frames[index]
    with frame_column:
        image_panel("Sampled frame", chosen.preview, f"Frame {chosen.index} · {playback_time(chosen.timestamp)}")
    with overlay_column:
        frame = Image.open(BytesIO(chosen.preview))
        if chosen.detections:
            frame = frame.resize((info.width, info.height))
            overlay = annotated(frame, chosen.detections, settings)
            image_panel("Detection overlay", jpeg_preview(overlay), chosen.prediction_state)
        else:
            image_panel("Detection overlay", caption=chosen.prediction_state, empty_title="Overlay unavailable")
    with st.container(border=True, key="card_video_timeline"):
        section("Sampled timeline", f"{len(frames)} frames · selected {index + 1} of {len(frames)}")
        back, select, forward = st.columns([1, 3, 1], gap="small", vertical_alignment="bottom")
        back.button("Previous", disabled=index == 0, on_click=move, args=(-1, widget), width="stretch")
        select.selectbox("Sampled frame", range(len(frames)), key=widget,
                         format_func=lambda item: f"{playback_time(frames[item].timestamp)} · Frame {frames[item].index}",
                         on_change=change_frame, args=(widget,))
        forward.button("Next", disabled=index == len(frames) - 1, on_click=move, args=(1, widget), width="stretch")
    if sample:
        st.caption("Simulated fixture · authored confidence scores and known table IDs.")
    else:
        st.caption("Real frames extracted. Persistent tracking requires a validated tracker.")
    if chosen.detections or mode == Mode.MODEL:
        metrics(table_metrics(settings, Counter(item.status for item in chosen.detections)))
    rows = [row for frame in frames for row in prediction_rows(
        session, frame.detections, frame.prediction_state, frame.index, frame.timestamp)]
    with st.expander("Selected-frame results and transitions"):
        prediction_table(settings, prediction_rows(session, chosen.detections, chosen.prediction_state),
                         "video")
        if transitions:
            origin = session.started - timedelta(seconds=info.duration)
            st.dataframe(pd.DataFrame([{
                "Time": playback_time((item.observation.when - origin).total_seconds()),
                "Table": item.observation.table_id, "Previous": settings.status(item.previous)["label"],
                "Current": settings.status(item.observation.status)["label"]
            } for item in transitions]), hide_index=True, width="stretch")
    export_predictions(rows, session, "Download video results CSV")
