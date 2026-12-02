from html import escape

import streamlit as st

from core.contracts import Status


def metrics(items):
    cards = [
        f"""<div class="ts-metric" style="--metric-color:{color}">
            <dt>{escape(label)}</dt><dd>{escape(str(value))}</dd>
        </div>"""
        for label, value, color in items
    ]
    st.html(f'<dl class="ts-metrics" data-count="{len(items)}" aria-label="Summary metrics">' + "".join(cards) + "</dl>")


def table_metrics(settings, counts):
    items = [("Tables detected", sum(counts.values()), "#326449")]
    for status in (Status.OCCUPIED, Status.AVAILABLE, Status.DIRTY):
        style = settings.status(status)
        items.append((style["label"], counts[status], style["color"]))
    return items
