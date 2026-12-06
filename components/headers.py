from base64 import b64encode
from functools import lru_cache
from html import escape

import streamlit as st

from utils.paths import ROOT


@lru_cache(maxsize=1)
def _dining_room_art():

    path = (
        ROOT
        / "assets"
        / "images"
        / "dining-room-hero.webp"
    )

    if not path.is_file():
        return ""

    return b64encode(
        path.read_bytes()
    ).decode("ascii")


def heading(
    title,
    description,
    mode,
    *,
    research=False,
    featured=False,
):

    theme = (
        " ts-heading-featured"
        if featured
        else ""
    )

    image = (
        _dining_room_art()
        if featured
        else ""
    )

    art = (
        f'<img class="ts-heading-art" '
        f'src="data:image/webp;base64,{image}" alt="">'
        if image
        else ""
    )

    description_html = (
        f"<p>{escape(description)}</p>"
        if description
        else ""
    )

    st.html(
        f"""
        <header class="ts-heading{theme}">
            {art}

            <div class="ts-heading-copy">

                <h1>{escape(title)}</h1>

                {description_html}

            </div>
        </header>
        """
    )


def section(title, caption=None):

    description = (
        f"<p>{escape(caption)}</p>"
        if caption
        else ""
    )

    st.html(
        f"""
        <div class="ts-section">

            <h2>{escape(title)}</h2>

            {description}

        </div>
        """
    )