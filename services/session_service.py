"""Streamlit-specific composition and isolated per-session data."""
import hashlib
import json
import logging

import streamlit as st

from core.contracts import Mode
from core.adaptive import Phase4CPreprocessor
from core.detection import InferenceOptions, YoloDetector, model_spec
from core.pipeline import AnalysisPipeline
from services.demo_service import FixtureDetector, seed_history
from services.history_service import History
from utils.paths import ROOT
from utils.resources import resource_path


ADAPTIVE_POLICY = "phase4c/outputs/20261204_112431_834520/frozen_adaptive_policy.json"
EXPECTED_ROUTER_SHA256 = "08bc5943d18195757dae1cf4529c5a0c827dc23f9db843686fd7c98f892b94c8"


def _validated_router_artifact(artifact, policy):
    if not isinstance(artifact, dict):
        raise ValueError("Phase 4c router artifact must be a mapping.")
    required = {"model", "feature_columns", "gate", "actions"}
    if not required.issubset(artifact):
        raise ValueError("Phase 4c router artifact is missing required fields.")

    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    actions = artifact["actions"]
    gate = artifact["gate"]
    if not isinstance(feature_columns, list) or feature_columns != policy.get("feature_columns"):
        raise ValueError("Router feature columns differ from the frozen Phase 4c policy.")
    if not isinstance(actions, list) or actions != policy.get("actions"):
        raise ValueError("Router actions differ from the frozen Phase 4c policy.")
    if type(gate) not in (int, float) or gate != policy.get("gate"):
        raise ValueError("Router gate differs from the frozen Phase 4c policy.")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Phase 4c router model must implement predict_proba.")

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None and list(model_features) != feature_columns:
        raise ValueError("Router model features differ from its artifact feature columns.")
    classes = getattr(model, "classes_", None)
    if classes is None or {str(value) for value in classes} != set(actions):
        raise ValueError("Router model classes differ from the frozen Phase 4c actions.")
    return model, feature_columns, float(gate)


def _adaptive_preprocessor():
    policy_path = resource_path(ADAPTIVE_POLICY)
    policy_bytes = policy_path.read_bytes()
    policy = json.loads(policy_bytes)
    router_path = ROOT / "models" / "quality_router.joblib"
    if not router_path.is_file():
        raise FileNotFoundError("The verified Phase 4c quality router is not cached locally.")
    digest = hashlib.sha256(router_path.read_bytes()).hexdigest()
    if digest != EXPECTED_ROUTER_SHA256 or policy.get("router_sha256") != digest:
        raise ValueError("Phase 4c router checksum does not match the frozen policy.")
    if policy.get("checkpoint_sha256") != "62d126fc40a9bdbd380a12e119c5d085dc9ff62942a2464ca902d30ade86f76c":
        raise ValueError("Phase 4c policy references a different detector checkpoint.")
    key = (str(router_path), router_path.stat().st_mtime_ns, router_path.stat().st_size,
           hashlib.sha256(policy_bytes).hexdigest())
    cached = st.session_state.get("adaptive_router")
    if cached is None or cached[0] != key:
        try:
            import joblib

            artifact = joblib.load(router_path)
        except ImportError as error:
            raise ValueError("Install scikit-learn and joblib for Phase 4c adaptive routing.") from error
        router, feature_columns, gate = _validated_router_artifact(artifact, policy)
        cached = (key, router, feature_columns, gate)
        st.session_state["adaptive_router"] = cached
    return Phase4CPreprocessor(cached[1], cached[2], cached[3])


def start(settings):
    st.session_state["settings"] = settings
    st.session_state["mode"] = settings.mode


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


def pipeline(settings, mode, *, fixture=False, video=False, confidence=None, adaptive=False):
    if mode == Mode.DEMO:
        return AnalysisPipeline(mode, FixtureDetector(video) if fixture else None), InferenceOptions()
    spec, message = model_spec(settings)
    if spec is None:
        raise ValueError(message)
    key = (spec.weights, spec.revision)
    cached = st.session_state.get("model_resource")
    if cached is None or cached[0] != key:
        try:
            cached = (key, YoloDetector(spec.weights, spec.checkpoint_sha256))
        except ImportError as error:
            raise ValueError("Install the optional YOLO dependencies in the model environment.") from error
        except Exception as error:
            logging.getLogger(__name__).exception("Checkpoint could not be loaded")
            raise ValueError("The local checkpoint could not be loaded or its labels did not match.") from error
        st.session_state["model_resource"] = cached
    options = InferenceOptions(spec.confidence if confidence is None else confidence,
                               spec.image_size, spec.iou, spec.max_det)
    preprocessor = _adaptive_preprocessor() if adaptive else None
    return AnalysisPipeline(mode, cached[1], preprocessor), options


def remember(name, default):
    """Keep saved values when the widget is removed by navigation."""
    st.session_state.setdefault(name, default)
    widget = "_" + name
    st.session_state.setdefault(widget, st.session_state[name])
    return widget


def save(name):
    st.session_state[name] = st.session_state["_" + name]
