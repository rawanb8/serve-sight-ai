from base64 import b64encode
from functools import lru_cache
from html import escape

import streamlit as st

from utils.paths import ROOT


@lru_cache(maxsize=1)
def _dining_room_art():
    image = ROOT / "assets" / "images" / "dining-room-hero.webp"
    return b64encode(image.read_bytes()).decode("ascii")


def heading(title, description, mode, *, research=False, featured=False):
    badge = "Research workspace" if research else ("Demo mode" if mode == "demo" else "Model mode")
    theme = " ts-heading-featured" if featured else ""
    art = (
        f'<img class="ts-heading-art" src="data:image/webp;base64,{_dining_room_art()}" alt="">'
        if featured else ""
    )
    context = "Simulated service" if featured and mode == "demo" else ""
    status = f"{badge} · {context}" if context else badge
    st.html(f"""<header class="ts-heading{theme}">
        {art}
        <div class="ts-heading-copy">
            <span class="ts-mode"><span aria-hidden="true"></span>{escape(status)}</span>
            <h1>{escape(title)}</h1>
            <p>{escape(description)}</p>
        </div>
    </header>""")


def section(title, caption=None):
    description = f"<p>{escape(caption)}</p>" if caption else ""
    st.html(f'<div class="ts-section"><h2>{escape(title)}</h2>{description}</div>')
