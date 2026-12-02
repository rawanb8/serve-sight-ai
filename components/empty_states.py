from html import escape

import streamlit as st


def empty(title, detail, compact=False):
    style = " ts-empty-small" if compact else ""
    st.html(f"""<div class="ts-empty{style}">
        <span class="ts-empty-icon" aria-hidden="true"></span>
        <div><strong>{escape(title)}</strong><p>{escape(detail)}</p></div>
    </div>""")
