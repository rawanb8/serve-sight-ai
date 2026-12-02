from html import escape

import streamlit as st


def table_grid(settings, ledger, reference, *, simulated=False):
    cards = []
    for table, item in sorted(ledger.current.items()):
        style = settings.status(item.status)
        minutes = max(0, int((reference - ledger.changed[table]).total_seconds() // 60))
        since = f"{minutes} min ago" if minutes else "Just now"
        score_label = "fixture score" if simulated else "confidence"
        score = f'<span>{item.confidence:.0%} {score_label}</span>' if item.confidence is not None else ""
        cards.append(f"""
        <li class="ts-floor-table" style="--status:{style['color']};--tint:{style['background']}">
            <div class="ts-table-setting"><strong>{escape(table)}</strong></div>
            <span class="ts-pill">{escape(style['label'])}</span>
            <div class="ts-table-meta"><span title="Last status change">{escape(since)}</span>{score}</div>
        </li>""")
    st.html('<ul class="ts-table-grid" aria-label="Dining room table status">' + "".join(cards) + "</ul>")


def service_log(entries):
    rows = []
    for when, table, message, color in entries:
        rows.append(f"""<li style="--event-color:{color}">
            <div><strong>{escape(table)}</strong><span>{escape(message)}</span></div>
            <time datetime="{when.isoformat()}">{when:%H:%M}</time>
        </li>""")
    st.html('<ol class="ts-service-log" aria-label="Recent activity, times in UTC">'
            + "".join(rows) + "</ol>")
