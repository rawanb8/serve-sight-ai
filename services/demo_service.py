"""Known annotations for the bundled schematics only."""
from datetime import timedelta

from core.contracts import (BoundingBox, CLASS_MAP, Detection, Mode, Status,
                            TableObservation, utc_now)
from utils.paths import ROOT


IMAGE = ROOT / "data/demo/dining-room.png"
VIDEO = ROOT / "data/demo/dining-room.mp4"
BOXES = tuple(BoundingBox(x - 63, y - 42, x + 63, y + 42)
              for y in (116, 300) for x in (146, 384, 622))
SCHEMATIC_SIZE = (768, 432)
# Four consecutive scenes in the video, each five seconds long.
SCENES = (
    (0, 1, 0, 1, 2, 1),
    (2, 1, 0, 1, 2, 1),
    (2, 0, 0, 2, 1, 1),
    (1, 0, 0, 2, 1, 1),
)
STILL = (0, 1, 0, 2, 1, 0)
CONFIDENCES = (.97, .94, .96, .91, .93, .89)


class FixtureDetector:
    def __init__(self, video=False):
        self.video = video

    def predict(self, prepared, options, original_size, timestamp=None):
        if original_size != SCHEMATIC_SIZE:
            raise ValueError("Bundled schematic dimensions disagree with the annotations.")
        scene = SCENES[min(int((timestamp or 0) // 5), len(SCENES) - 1)] if self.video else STILL
        return tuple(Detection(f"D{index + 1:03}", class_id, CLASS_MAP[class_id],
                               CONFIDENCES[index], BOXES[index], Mode.DEMO,
                               table_id=f"T-{index + 1:02}", timestamp=timestamp)
                     for index, class_id in enumerate(scene))


class FixtureTracker:
    """Use only the authored IDs of the controlled demo video."""
    def __init__(self, started):
        self.started = started

    def observe(self, detections, timestamp, session_id):
        when = self.started + timedelta(seconds=timestamp)
        observed = {item.table_id: item for item in detections}
        return tuple(
            TableObservation(table, observed[table].status if table in observed else Status.UNKNOWN,
                             when, session_id, observed[table].confidence if table in observed else None, True)
            for table in (f"T-{index + 1:02}" for index in range(len(BOXES)))
        )


def seed_history(history):
    now = utc_now()
    sample = FixtureDetector().predict(None, None, SCHEMATIC_SIZE)
    for age, override in ((55, {1: Status.OCCUPIED, 4: Status.DIRTY, 5: Status.AVAILABLE}),
                          (35, {1: Status.DIRTY, 5: Status.AVAILABLE}),
                          (13, {5: Status.AVAILABLE}), (6, {})):
        history.observe_batch([
            TableObservation(item.table_id, override.get(index, item.status),
                             now - timedelta(minutes=age), "demo-overview", item.confidence)
            for index, item in enumerate(sample)
        ])
