import pandas as pd
import streamlit as st

from components.empty_states import empty
from components.headers import heading, section
from components.metrics import metrics
from core.contracts import AlertState, Mode, Status
from services.csv_service import ACTIVITY, ALERTS, download_bytes
from services.session_service import context, history


settings, mode = context()
ledger = history()
alerts = ledger.cleaning.alerts
heading("Activity & alerts", "Review cleaning requests and follow changes across the dining room.", mode)
if mode == Mode.DEMO:
    st.caption("Simulated activity · changes to these alerts are stored in this demo session.")
alert_styles = {
    AlertState.PENDING: settings.status(Status.DIRTY),
    AlertState.ACKNOWLEDGED: settings.status(Status.OCCUPIED),
    AlertState.RESOLVED: settings.status(Status.AVAILABLE),
}
metrics([(state.value, sum(alert.state == state for alert in alerts), alert_styles[state]["color"])
         for state in AlertState])

left, right = st.columns([1, 1.1], gap="medium")
with left, st.container(border=True, key="card_cleaning_alerts"):
    section("Cleaning alerts")
    states = st.multiselect("Alert state", list(AlertState), key="alert_state_filter")
    displayed = [alert for alert in reversed(alerts) if not states or alert.state in states]
    if not displayed:
        if states and alerts:
            empty("No alerts match these filters", "Choose another alert state to see more results.", compact=True)
        else:
            empty("No active alerts", "Confirmed cleaning requests will appear here.", compact=True)
    for alert in displayed:
        style = alert_styles[alert.state]
        color, tint = style["color"], style["background"]
        with st.expander(f"{alert.table_id} · {alert.type} · {alert.state}", expanded=alert is displayed[0]):
            st.html(f'<span class="ts-pill" style="--status:{color};--tint:{tint}">{alert.state}</span>')
            st.write(alert.description)
            st.caption(f"Created {alert.created:%Y-%m-%d %H:%M} UTC · Alert {alert.alert_id[:8]} · Source {alert.session_id[:12]}",
                       help=f"Alert ID {alert.alert_id}. Source session {alert.session_id}.")
            for event in alert.events:
                st.caption(f"{event.when:%H:%M:%S} UTC · {event.state} · {event.action}")
            if alert.state != AlertState.RESOLVED:
                ack, resolve = st.columns(2)
                ack.button("Acknowledge", key=f"ack:{alert.alert_id}", width="stretch",
                           disabled=alert.state == AlertState.ACKNOWLEDGED,
                           on_click=ledger.cleaning.change, args=(alert.alert_id, AlertState.ACKNOWLEDGED))
                resolve.button("Resolve", key=f"resolve:{alert.alert_id}", width="stretch",
                               on_click=ledger.cleaning.change, args=(alert.alert_id, AlertState.RESOLVED))
    alert_rows = [dict(alert_id=alert.alert_id, table_id=alert.table_id, alert_type=alert.type,
                       created_utc=alert.created.isoformat(), state=event.state,
                       description=alert.description, source_session=alert.session_id,
                       event_timestamp_utc=event.when.isoformat(), event_action=event.action,
                       event_source_session=event.session_id, mode=mode)
                  for alert in alerts for event in alert.events]
    st.download_button("Download alert history CSV", download_bytes(ALERTS, alert_rows),
                       f"{mode}-alert-history.csv", "text/csv", on_click="ignore", disabled=not alert_rows)

with right, st.container(border=True, key="card_status_changes"):
    section("Status changes")
    entries = sorted(ledger.transitions, key=lambda item: item.observation.when, reverse=True)
    tables = sorted({item.observation.table_id for item in entries})
    selected = st.multiselect("Filter by table", tables, key="activity_tables")
    shown = [item for item in entries if not selected or item.observation.table_id in selected]
    if shown:
        st.dataframe(pd.DataFrame([{
            "Time (UTC)": item.observation.when.strftime("%Y-%m-%d %H:%M"),
            "Table": item.observation.table_id, "Previous": settings.status(item.previous)["label"],
            "Current": settings.status(item.observation.status)["label"]
        } for item in shown]), hide_index=True, width="stretch")
    else:
        empty("No status changes in this view", "Table transitions appear here as they are recorded.", compact=True)
    rows = [dict(timestamp_utc=item.observation.when.isoformat(), table_id=item.observation.table_id,
                 previous_class=item.previous, current_class=item.observation.status,
                 session_id=item.observation.session_id, mode=mode) for item in entries]
    st.download_button("Download activity CSV", download_bytes(ACTIVITY, rows),
                       f"{mode}-activity.csv", "text/csv", on_click="ignore", disabled=not rows)
