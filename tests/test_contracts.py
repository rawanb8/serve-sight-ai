from datetime import datetime, timezone

import pytest

from core.contracts import CLASS_MAP, BoundingBox, Detection, Mode, Status
from services.demo_service import IMAGE, SCHEMATIC_SIZE, STILL, FixtureDetector
from utils.configuration import load_settings
from utils.validation import decode_image


def test_mapping_matches_configuration():
    assert {str(index): status.value for index, status in CLASS_MAP.items()} == load_settings().classes


@pytest.mark.parametrize("coords", [(-1, 0, 10, 20), (2, 0, 2, 20), (0, 2, 10, 1), (0., 0, 3, 3)])
def test_invalid_bounding_boxes(coords):
    with pytest.raises(ValueError):
        BoundingBox(*coords)


def test_detection_rejects_inconsistent_labels_and_scores():
    for label, confidence in ((Status.AVAILABLE, .3), (Status.OCCUPIED, float("nan"))):
        with pytest.raises(ValueError):
            Detection("D01", 0, label, confidence, BoundingBox(0, 0, 5, 5), Mode.DEMO)


def test_bundle_matches_fixture_annotations():
    image = decode_image(IMAGE.read_bytes(), 10**6, 10**6)
    assert image.size == SCHEMATIC_SIZE
    hits = FixtureDetector().predict(None, None, image.size)
    assert tuple(hit.class_id for hit in hits) == STILL
    assert hits == FixtureDetector().predict(None, None, image.size)
    assert len({hit.table_id for hit in hits}) == 6
    assert all(hit.box.x2 <= image.width and hit.box.y2 <= image.height for hit in hits)


def test_missing_detection_is_unknown():
    from services.demo_service import FixtureTracker

    tracker = FixtureTracker(datetime.now(timezone.utc))
    observed = tracker.observe((), 0., "test")
    assert all(item.status == Status.UNKNOWN and item.confidence is None for item in observed)
