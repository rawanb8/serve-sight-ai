"""A tracker is scoped to one source and owns association and missing observations."""
from typing import Protocol

from core.contracts import Detection, TableObservation


class TableTracker(Protocol):
    def observe(self, detections: tuple[Detection, ...], timestamp: float,
                session_id: str) -> tuple[TableObservation, ...]: ...


class NoTracker:
    def observe(self, detections, timestamp, session_id):
        return ()
