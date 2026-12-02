"""Streamlit-specific composition and isolated per-session data."""
import logging

import streamlit as st

from core.contracts import Mode
from core.detection import InferenceOptions, YoloDetector, model_spec
from core.pipeline import AnalysisPipeline
from services.demo_service import FixtureDetector, seed_history
from services.history_service import History


def start(settings):
    st.session_state["settings"] = settings
    st.session_state.setdefault("mode", settings.mode)


def context():
    return st.session_state.settings, Mode(st.session_state.mode)


def history():
    settings, mode = context()
    key = f"history:{mode}"
    if key not in st.session_state:
        ledger = History(settings.alerts["video_confirmations"])
        if mode == Mode.DEMO:
            seed_history(ledger)
        st.session_state[key] = ledger
    return st.session_state[key]


def pipeline(settings, mode, *, fixture=False, video=False, confidence=None):
    if mode == Mode.DEMO:
        return AnalysisPipeline(mode, FixtureDetector(video) if fixture else None), InferenceOptions()
    spec, message = model_spec(settings)
    if spec is None:
        raise ValueError(message)
    key = (spec.weights, spec.revision)
    cached = st.session_state.get("model_resource")
    if cached is None or cached[0] != key:
        try:
            cached = (key, YoloDetector(spec.weights))
        except ImportError as error:
            raise ValueError("Install the optional YOLO dependencies in the model environment.") from error
        except Exception as error:
            logging.getLogger(__name__).exception("Checkpoint could not be loaded")
            raise ValueError("The local checkpoint could not be loaded or its labels did not match.") from error
        st.session_state["model_resource"] = cached
    options = InferenceOptions(spec.confidence if confidence is None else confidence, spec.image_size)
    return AnalysisPipeline(mode, cached[1]), options


def remember(name, default):
    """Keep saved values when the widget is removed by navigation."""
    st.session_state.setdefault(name, default)
    widget = "_" + name
    st.session_state.setdefault(widget, st.session_state[name])
    return widget


def save(name):
    st.session_state[name] = st.session_state["_" + name]
