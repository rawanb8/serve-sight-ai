from collections import Counter
from html import escape

import streamlit as st

from components.charts import distribution, occupancy
from components.empty_states import empty
from components.headers import heading, section
from components.metrics import metrics, table_metrics
from components.status_cards import service_log, table_grid
from core.contracts import AlertState, Mode, Status, utc_now
from services.session_service import context, history


settings, mode = context()
ledger = history()
latest = st.session_state.get(f"latest:{mode}")
if not ledger.current and latest is None:
    heading("Restaurant overview", "Your dining room’s latest table observations will appear here.",
            mode, featured=True)
    empty("Ready for the first analysis", "Analyze an image or sample a video in Model mode to populate the overview.")
    st.stop()

counts = ledger.counts if ledger.current else Counter(item.status for item in latest[0])
total = sum(counts.values())
occupied = counts[Status.OCCUPIED]
dirty = counts[Status.DIRTY]
rate = ledger.occupancy_rate if ledger.current else (occupied / total if total else None)
pending = sum(alert.state == AlertState.PENDING for alert in ledger.cleaning.alerts)
if total:
    summary = f"{occupied} of {total} tables occupied · {dirty} {'table needs' if dirty == 1 else 'tables need'} cleaning."
else:
    summary = "The latest analysis contains no table detections."
heading("Restaurant overview", summary, mode, featured=True)
metrics(table_metrics(settings, counts) + [
    ("Occupancy rate", "—" if rate is None else f"{rate:.0%}", "#8F651F"),
    ("Pending alerts", pending, settings.status(Status.DIRTY)["color"]),
])
if not ledger.current:
    st.caption(f"Latest analysis · {latest[1]} · persistent table IDs require a configured tracker.")

floor, service = st.columns([1.55, 1], gap="medium")
with floor:
    with st.container(border=True, key="card_table_status"):
        section("Dining room floor", "Illustrative layout · table positions are schematic." if ledger.current else None)
        if ledger.current:
            table_grid(settings, ledger, utc_now(), simulated=mode == Mode.DEMO)
        else:
            empty("Table identities pending", "A configured tracker will attach persistent IDs to table observations.", compact=True)
    with st.container(border=True, key="card_occupancy"):
        section("Occupancy history")
        points = [(date, rate) for date, rate in ledger.occupancy if rate is not None]
        if len(points) >= 2:
            occupancy(points)
        else:
            empty("Occupancy history is building", "The trend appears after two occupancy observations.", compact=True)

with service:
    with st.container(border=True, key="card_distribution"):
        section("Status distribution")
        if counts:
            with st.container(key="service_mix"):
                graph, breakdown = st.columns([1, 1.16], gap="small", vertical_alignment="center")
                with graph:
                    distribution(settings, counts)
                with breakdown:
                    rows = []
                    for status in Status:
                        if counts[status]:
                            style = settings.status(status)
                            rows.append(
                                f'<li style="--status:{style["color"]}">'
                                f'<span>{escape(style["label"])}</span><strong>{counts[status]}</strong></li>'
                            )
                    st.html('<ul class="ts-status-breakdown" aria-label="Tables by status">' + "".join(rows) + "</ul>")
        else:
            empty("No detections", "No tables met the analysis criteria.", compact=True)

    with st.container(border=True, key="card_recent"):
        section("Recent activity", "Table changes and cleaning events · UTC")
        recent = []
        for item in ledger.transitions:
            current = settings.status(item.observation.status)
            previous = settings.status(item.previous)
            recent.append((item.observation.when, item.observation.table_id,
                           f"{previous['label']} → {current['label']}", current["color"]))
        for alert in ledger.cleaning.alerts:
            for event in alert.events:
                status = Status.AVAILABLE if event.state == AlertState.RESOLVED else Status.DIRTY
                recent.append((event.when, alert.table_id, f"{alert.type} · {event.state}",
                               settings.status(status)["color"]))
        if recent:
            service_log(sorted(recent, reverse=True)[:5])
        else:
            empty("Service log is clear", "Table changes and cleaning alerts will appear as they are recorded.", compact=True)
