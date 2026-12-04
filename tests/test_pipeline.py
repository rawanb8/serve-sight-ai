from io import BytesIO

import pytest
from PIL import Image

from core.contracts import Mode
from core.detection import model_spec
from core.pipeline import AnalysisPipeline
from utils.configuration import load_settings
from utils.validation import decode_image


@pytest.mark.parametrize("mode,state", [(Mode.DEMO, "Detection unavailable for uploads"),
                                         (Mode.MODEL, "Integration pending")])
def test_pipeline_without_detector(mode, state):
    image = Image.new("RGB", (50, 25))
    analysis = AnalysisPipeline(mode).analyze(image)
    assert analysis.prediction_state == state
    assert analysis.detections == ()
    assert analysis.original is analysis.processed is image
    assert analysis.elapsed_ms >= 0


def test_image_decoding_uses_format_pixels_and_byte_limits():
    buffer = BytesIO()
    Image.new("RGBA", (40, 50)).save(buffer, "PNG")
    data = buffer.getvalue()
    assert decode_image(data, 1000, 2000).mode == "RGB"
    for payload, bytes_limit, pixels in ((b"junk", 1000, 2000), (data, 10, 2000), (data, 1000, 100)):
        with pytest.raises(ValueError):
            decode_image(payload, bytes_limit, pixels)


def test_missing_model_is_explicit():
    spec, status = model_spec(load_settings())
    assert spec is not None
    assert status == "Local artifacts configured"
