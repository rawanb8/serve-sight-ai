import numpy as np
import pytest

from core.preprocessing import (adaptive_gamma, clahe_luminance, edge_map,
                                gamma_correct, percentile_stretch,
                                spatial_filter)


def test_gamma_matches_phase2_lut_and_rejects_invalid_gamma():
    image = np.full((16, 16, 3), 64, dtype=np.uint8)
    expected = round(255 * (64 / 255) ** 0.7)
    assert int(gamma_correct(image)[0, 0, 0]) == expected
    with pytest.raises(ValueError):
        gamma_correct(image, 0)


def test_adaptive_gamma_uses_recorded_phase2_exposure_gate():
    dark = np.full((16, 16, 3), 40, dtype=np.uint8)
    bright = np.full((16, 16, 3), 180, dtype=np.uint8)
    restored, dark_info = adaptive_gamma(dark)
    unchanged, bright_info = adaptive_gamma(bright)
    assert dark_info["enhancement_required"] is True
    assert dark_info["method"] == "Gamma"
    assert restored.mean() > dark.mean()
    assert bright_info["enhancement_required"] is False
    assert bright_info["method"] == "Baseline"
    np.testing.assert_array_equal(unchanged, bright)


@pytest.mark.parametrize("operation", [
    percentile_stretch, clahe_luminance, edge_map,
    lambda image: spatial_filter(image, "Gaussian_3x3"),
    lambda image: spatial_filter(image, "Median_3x3"),
])
def test_phase2_image_operations_preserve_rgb_shape_and_dtype(operation):
    image = np.arange(32 * 24 * 3, dtype=np.uint8).reshape(24, 32, 3)
    output = operation(image)
    assert output.shape == image.shape
    assert output.dtype == np.uint8
