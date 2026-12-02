from html import escape
from io import BytesIO

from PIL import ImageDraw

import streamlit as st

from components.empty_states import empty


def jpeg_preview(image, width=960):
    preview = image.copy()
    preview.thumbnail((width, width))
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def annotated(image, detections, settings):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for item in detections:
        box = item.box
        style = settings.status(item.status)
        label = f"{item.table_id or item.detection_id} · {style['label']} · {item.confidence:.0%}"
        draw.rectangle((box.x1, box.y1, box.x2 - 1, box.y2 - 1),
                       outline=style["color"], width=max(2, min(canvas.size) // 130))
        scale = max(11, min(canvas.size) // 34)
        width = draw.textlength(label, font_size=scale)
        left = min(box.x1, max(0, int(canvas.width - width - 8)))
        top = max(0, box.y1 - scale - 6)
        draw.rectangle((left, top, left + width + 8, top + scale + 6), fill=style["background"])
        draw.text((left + 4, top + 1), label, fill="#222920", font_size=scale)
    return canvas


def panel_title(title):
    st.html(f'<h3 class="ts-panel-title">{escape(title)}</h3>')


def image_panel(title, image=None, caption=None, *, empty_title="Awaiting analysis"):
    key = title.lower().replace(" ", "_")
    with st.container(border=True, key=f"card_media_{key}"):
        panel_title(title)
        if image is None:
            empty(empty_title, caption or "Results appear after the analysis runs.", compact=True)
        else:
            st.image(image, width="stretch")
            if caption:
                st.caption(caption)
