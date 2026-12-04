"""Trusted local YOLO adapter. Importing this module never imports Ultralytics."""
import json
import hashlib
from dataclasses import dataclass
from importlib.util import find_spec
from math import ceil, floor
from typing import Protocol

import numpy as np

from core.contracts import BoundingBox, CLASS_MAP, Detection, Mode
from utils.paths import ROOT, inside


@dataclass(frozen=True)
class InferenceOptions:
    confidence: float = 0.35
    image_size: int = 640
    iou: float = 0.7
    max_det: int = 100


class Detector(Protocol):
    def predict(self, prepared, options: InferenceOptions, original_size, timestamp=None
                ) -> tuple[Detection, ...]: ...


@dataclass(frozen=True)
class ModelSpec:
    weights: str
    revision: tuple[int, int]
    image_size: int
    confidence: float
    iou: float
    max_det: int
    checkpoint_sha256: str


def missing_model_dependencies() -> tuple[str, ...]:
    return tuple(name for name in ("torch", "ultralytics") if find_spec(name) is None)


def model_spec(settings):
    weights = inside(ROOT, settings.model["weights"])
    config = inside(ROOT, settings.model["settings"])
    if weights.suffix.lower() != ".pt" or not weights.is_file() or not config.is_file():
        return None, "Checkpoint and inference settings are required."
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
        file_info = weights.stat()
        size = data["image_size"]
        confidence = data["confidence"]
        iou = data["nms_iou"]
        max_det = data["max_det"]
        checkpoint_sha256 = data["checkpoint_sha256"]
        if (data["preprocessing"] != "identity" or data["classes"] != settings.classes
                or type(size) is not int or not 32 <= size <= 4096
                or type(confidence) not in (int, float) or not 0 <= confidence <= 1
                or type(iou) not in (int, float) or not 0 <= iou <= 1
                or type(max_det) is not int or max_det < 1
                or not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64):
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError):
        return None, "Check model settings, preprocessing and class mapping."
    return ModelSpec(str(weights), (file_info.st_mtime_ns, file_info.st_size),
                     size, confidence, iou, max_det, checkpoint_sha256), "Local artifacts configured"


class YoloDetector:
    def __init__(self, weights, expected_sha256):
        from ultralytics import YOLO

        digest = hashlib.sha256()
        with open(weights, "rb") as checkpoint:
            for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("Checkpoint SHA-256 does not match the final Phase 4 inference configuration.")
        self.model = YOLO(weights, task="detect")
        if self.model.names != {index: status.value for index, status in CLASS_MAP.items()}:
            raise ValueError("Checkpoint labels must match the configured class map.")

    def predict(self, prepared, options, original_size, timestamp=None):
        # Ultralytics expects BGR for ndarray input and handles its own letterboxing.
        bgr = np.asarray(prepared.inference)[:, :, ::-1].copy()
        result = self.model.predict(
            bgr, conf=options.confidence, imgsz=options.image_size,
            iou=options.iou, max_det=options.max_det, verbose=False
        )[0]
        width, height = original_size
        detections = []
        for index, row in enumerate(result.boxes.data.cpu().tolist()):
            *coords, confidence, class_id = row
            class_id = int(class_id)
            x1, y1, x2, y2 = prepared.to_original(tuple(coords))
            left, top = max(0, floor(x1)), max(0, floor(y1))
            right, bottom = min(width, ceil(x2)), min(height, ceil(y2))
            if right > left and bottom > top:
                detections.append(Detection(f"D{index + 1:03}", class_id, CLASS_MAP[class_id],
                                            confidence, BoundingBox(left, top, right, bottom),
                                            Mode.MODEL, timestamp=timestamp))
        return tuple(detections)
