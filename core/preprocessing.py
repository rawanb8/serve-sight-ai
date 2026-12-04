from dataclasses import dataclass
from typing import Callable, Protocol

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PreparedImage:
    preview: Image.Image
    inference: Image.Image
    # Map xyxy coordinates from the inference image back to the decoded original.
    to_original: Callable[[tuple[float, ...]], tuple[float, ...]]
    label: str


class Preprocessor(Protocol):
    def prepare(self, image: Image.Image) -> PreparedImage: ...


class IdentityPreprocessor:
    def prepare(self, image):
        return PreparedImage(image, image, lambda box: box, "RGB decoding only")


EXPOSURE_MEAN_THRESHOLD = 93.004
EXPOSURE_SHADOW_THRESHOLD = 85
EXPOSURE_MIN_SHADOW_FRACTION = 0.50


def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H×W×3 RGB image.")
    if rgb.dtype != np.uint8 or min(rgb.shape[:2]) <= 0:
        raise ValueError("Expected a non-empty uint8 RGB image.")
    return rgb


def gamma_correct(rgb: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    rgb = _validate_rgb(rgb)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be positive and finite.")
    lut = np.clip(np.rint(255 * (np.arange(256) / 255.0) ** gamma),
                  0, 255).astype(np.uint8)
    return cv2.LUT(rgb, lut)


def exposure_assessment(rgb: np.ndarray) -> dict:
    rgb = _validate_rgb(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean_intensity = float(gray.mean())
    shadow_fraction = float(np.mean(gray < EXPOSURE_SHADOW_THRESHOLD))
    return {
        "mean_intensity": mean_intensity,
        "shadow_fraction": shadow_fraction,
        "enhancement_required": (
            mean_intensity < EXPOSURE_MEAN_THRESHOLD
            and shadow_fraction >= EXPOSURE_MIN_SHADOW_FRACTION
        ),
    }


def adaptive_gamma(rgb: np.ndarray, gamma: float = 0.7) -> tuple[np.ndarray, dict]:
    rgb = _validate_rgb(rgb)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be positive and finite.")
    assessment = exposure_assessment(rgb)
    if assessment["enhancement_required"]:
        assessment.update(method="Gamma", gamma=float(gamma))
        return gamma_correct(rgb, gamma), assessment
    assessment.update(method="Baseline", gamma=1.0)
    return rgb.copy(), assessment


def percentile_stretch(rgb: np.ndarray) -> np.ndarray:
    rgb = _validate_rgb(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    low, high = np.percentile(luminance, [1, 99])
    if high <= low:
        return rgb.copy()
    lab[:, :, 0] = np.clip((luminance - low) * 255 / (high - low),
                           0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def clahe_luminance(rgb: np.ndarray) -> np.ndarray:
    rgb = _validate_rgb(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        lab[:, :, 0]
    )
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def spatial_filter(rgb: np.ndarray, method: str) -> np.ndarray:
    rgb = _validate_rgb(rgb)
    filters = {
        "Gaussian_3x3": lambda: cv2.GaussianBlur(rgb, (3, 3), 0),
        "Median_3x3": lambda: cv2.medianBlur(rgb, 3),
    }
    if method not in filters:
        raise ValueError(f"Unsupported spatial filter: {method}")
    return filters[method]()


def edge_map(rgb: np.ndarray) -> np.ndarray:
    rgb = _validate_rgb(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def image_quality_metrics(rgb: np.ndarray) -> dict[str, float]:
    rgb = _validate_rgb(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "edge_density": float(np.mean(cv2.Canny(gray, 50, 150) > 0)),
        "clipping": float(np.mean((gray == 0) | (gray == 255))),
    }
