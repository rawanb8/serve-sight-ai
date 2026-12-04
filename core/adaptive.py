"""Phase 4c quality routing, ported from the recorded automatic-routing notebook."""
from __future__ import annotations

from math import isfinite

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from core.preprocessing import PreparedImage


def _mad(values: np.ndarray) -> float:
    median = np.median(values)
    return float(np.median(np.abs(values - median)))


def quality_features(bgr: np.ndarray) -> dict[str, float]:
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Phase 4c quality routing requires a uint8 BGR image.")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    median = cv2.medianBlur(gray, 3)
    residual = gray - median
    absolute_residual = np.abs(residual)
    gx = cv2.Sobel(median, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(median, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.hypot(gx, gy)
    smooth = gradient <= np.percentile(gradient, 35)
    smooth_residual = residual[smooth] if smooth.any() else residual.ravel()
    percentiles = np.percentile(gray, [1, 5, 25, 50, 75, 95, 99])
    extreme = np.all((bgr == 0) | (bgr == 255), axis=2)
    bgr_float = bgr.astype(np.float32)
    channel_residuals = [
        bgr_float[:, :, index] - cv2.medianBlur(bgr_float[:, :, index], 3)
        for index in range(3)
    ]
    features = {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "range90": float(percentiles[5] - percentiles[1]),
        "dark_fraction": float((gray < 40).mean()),
        "bright_fraction": float((gray > 215).mean()),
        "residual_mad": _mad(residual),
        "smooth_residual_mad": _mad(smooth_residual),
        "residual_mean": float(absolute_residual.mean()),
        "residual_p90": float(np.percentile(absolute_residual, 90)),
        "residual_p99": float(np.percentile(absolute_residual, 99)),
        "isolated_extreme": float((extreme & (absolute_residual > 35)).mean()),
        "extreme_fraction": float(extreme.mean()),
        "gray_tail": float(((gray < 3) | (gray > 252)).mean()),
        "gradient_median": float(np.median(gradient)),
        "gradient_p90": float(np.percentile(gradient, 90)),
        "laplacian_std": float(cv2.Laplacian(gray, cv2.CV_32F).std()),
        "channel_residual_mad": float(np.mean([_mad(item) for item in channel_residuals])),
        "channel_residual_disagreement": float(np.mean(np.abs(channel_residuals[0] - channel_residuals[2]))),
        "p1": float(percentiles[0]),
        "p5": float(percentiles[1]),
        "p25": float(percentiles[2]),
        "p50": float(percentiles[3]),
        "p75": float(percentiles[4]),
        "p95": float(percentiles[5]),
        "p99": float(percentiles[6]),
    }
    return features


def _apply_action(bgr: np.ndarray, action: str) -> np.ndarray:
    if action == "none":
        return bgr.copy()
    if action == "median_3":
        return cv2.medianBlur(bgr, 3)
    if action == "gamma_065":
        lut = np.clip(255 * (np.arange(256) / 255.0) ** 0.65, 0, 255).astype(np.uint8)
        return cv2.LUT(bgr, lut)
    raise ValueError(f"Unsupported Phase 4c restoration action: {action}")


class Phase4CPreprocessor:
    def __init__(self, router, feature_columns: list[str], gate: float = 0.5):
        if not 0 <= gate <= 1:
            raise ValueError("Adaptive routing gate must be in [0, 1].")
        self.router = router
        self.feature_columns = feature_columns
        self.gate = gate

    def prepare(self, image: Image.Image) -> PreparedImage:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        features = quality_features(bgr)
        missing = [name for name in self.feature_columns if name not in features]
        if missing:
            raise ValueError(f"Router requires unsupported quality features: {', '.join(missing)}")
        vector = pd.DataFrame([[features[name] for name in self.feature_columns]],
                              columns=self.feature_columns)
        probabilities = self.router.predict_proba(vector)
        if probabilities.shape != (1, len(self.router.classes_)):
            raise ValueError("Quality router returned an unexpected probability matrix.")
        index = int(np.argmax(probabilities[0]))
        score = float(probabilities[0][index])
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Quality router returned an invalid score.")
        proposed = str(self.router.classes_[index])
        action = proposed if score >= self.gate else "none"
        restored = _apply_action(bgr, action)
        if restored.shape != bgr.shape or restored.dtype != np.uint8:
            raise ValueError("Restoration changed image geometry or dtype.")
        restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
        label = (f"Phase 4c exploratory adaptive preprocessing · action={action} · "
                 f"router score={score:.3f} (uncalibrated) · gate={self.gate:.2f}")
        return PreparedImage(image, Image.fromarray(restored_rgb), lambda box: box, label)
