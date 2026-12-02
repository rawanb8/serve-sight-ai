"""Stable download schemas and CSV validation."""
import csv
from io import StringIO

import pandas as pd


PREDICTIONS = ("session_id", "source", "frame_index", "timestamp_seconds", "detection_id",
               "table_id", "class_id", "canonical_class", "confidence", "x1", "y1", "x2", "y2",
               "mode", "simulated", "prediction_state")
ACTIVITY = ("timestamp_utc", "table_id", "previous_class", "current_class", "session_id", "mode")
ALERTS = ("alert_id", "table_id", "alert_type", "created_utc", "state", "description",
          "source_session", "event_timestamp_utc", "event_action", "event_source_session", "mode")


def download_bytes(columns, rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        # Prevent external text from becoming spreadsheet formulas when a CSV is opened.
        writer.writerow({key: "'" + value if isinstance(value, str) and
                         value.lstrip().startswith(("=", "+", "-", "@")) else value
                         for key, value in row.items()})
    return buffer.getvalue().encode("utf-8-sig")


def read_csv(path, required):
    try:
        data = pd.read_csv(path, encoding="utf-8-sig")
    except FileNotFoundError as error:
        raise ValueError("File pending.") from error
    except pd.errors.EmptyDataError as error:
        raise ValueError("The CSV is empty.") from error
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError("The CSV could not be read.") from error
    missing = set(required).difference(data.columns)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    if data.empty:
        raise ValueError("The CSV contains no data rows.")
    return data


def prediction_rows(session, detections, state, index=None, timestamp=None):
    base = dict(session_id=session.session_id, source=session.source, frame_index=index,
                timestamp_seconds=None if timestamp is None else round(timestamp, 6),
                mode=session.mode.value, simulated=session.simulated, prediction_state=state)
    if not detections:
        return [base]
    return [dict(base, detection_id=item.detection_id, table_id=item.table_id,
                 class_id=item.class_id, canonical_class=item.status.value,
                 confidence=round(item.confidence, 5), x1=item.box.x1, y1=item.box.y1,
                 x2=item.box.x2, y2=item.box.y2) for item in detections]
