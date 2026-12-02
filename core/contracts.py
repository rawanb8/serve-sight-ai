"""Application contracts use RGB images, UTC dates and original-image pixel boxes."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from math import isfinite
from uuid import uuid4

from PIL import Image


class Status(StrEnum):
    OCCUPIED = "occupied"
    AVAILABLE = "unoccupied-clean"
    DIRTY = "unoccupied-dirty"
    UNKNOWN = "unknown"


CLASS_MAP = dict(enumerate((Status.OCCUPIED, Status.AVAILABLE, Status.DIRTY)))


class Mode(StrEnum):
    DEMO = "demo"
    MODEL = "model"


def utc_now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self):
        if any(type(item) is not int for item in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("Box coordinates must be integers.")
        if not (0 <= self.x1 < self.x2 and 0 <= self.y1 < self.y2):
            raise ValueError("Box must have positive area and a nonnegative origin.")


@dataclass(frozen=True)
class Detection:
    detection_id: str
    class_id: int
    status: Status
    confidence: float
    box: BoundingBox
    mode: Mode
    table_id: str | None = None
    timestamp: float | None = None

    def __post_init__(self):
        if CLASS_MAP.get(self.class_id) != self.status:
            raise ValueError("Detection class and canonical status disagree.")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between zero and one.")
        if self.timestamp is not None and (not isfinite(self.timestamp) or self.timestamp < 0):
            raise ValueError("Video timestamps must be finite and nonnegative.")


@dataclass(frozen=True)
class AnalysisSession:
    mode: Mode
    source: str
    kind: str
    simulated: bool = False
    session_id: str = field(default_factory=lambda: uuid4().hex)
    started: datetime = field(default_factory=utc_now)


@dataclass(frozen=True)
class ImageAnalysis:
    original: Image.Image
    processed: Image.Image
    detections: tuple[Detection, ...]
    elapsed_ms: float
    prediction_state: str
    preprocessing_label: str


@dataclass(frozen=True)
class VideoFrameAnalysis:
    index: int
    timestamp: float
    preview: bytes
    detections: tuple[Detection, ...]
    prediction_state: str


@dataclass(frozen=True)
class TableObservation:
    table_id: str
    status: Status
    when: datetime
    session_id: str
    confidence: float | None = None
    video: bool = False


@dataclass(frozen=True)
class TableTransition:
    previous: Status
    observation: TableObservation


class AlertState(StrEnum):
    PENDING = "Pending"
    ACKNOWLEDGED = "Acknowledged"
    RESOLVED = "Resolved"


@dataclass(frozen=True)
class AlertEvent:
    state: AlertState
    when: datetime
    action: str
    session_id: str


@dataclass
class Alert:
    table_id: str
    session_id: str
    created: datetime
    alert_id: str = field(default_factory=lambda: uuid4().hex)
    type: str = "Cleaning required"
    description: str = "An unoccupied table needs cleaning."
    events: list[AlertEvent] = field(default_factory=list)

    @property
    def state(self):
        return self.events[-1].state if self.events else AlertState.PENDING


@dataclass(frozen=True)
class ResearchArtifact:
    phase: int
    section: str
    title: str
    file: str
    required_columns: tuple[str, ...]
    x: str | None = None
    y: str | None = None
