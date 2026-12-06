from html import escape
from io import BytesIO

import streamlit as st

from PIL import ImageDraw

from components.empty_states import empty


def jpeg_preview(image, width=960):

    preview = image.copy().convert(
        "RGB"
    )

    preview.thumbnail(
        (width, width)
    )

    buffer = BytesIO()

    preview.save(
        buffer,
        format="JPEG",
        quality=88,
    )

    return buffer.getvalue()


def annotated(
    image,
    detections,
    settings,
    *,
    show_labels=True,
    show_confidence=True,
    show_boxes=True,
):

    canvas = image.copy().convert(
        "RGB"
    )

    draw = ImageDraw.Draw(
        canvas
    )

    thickness = max(
        2,
        min(canvas.size) // 180,
    )

    font_size = max(
        12,
        min(canvas.size) // 35,
    )

    for item in detections:

        box = item.box

        style = settings.status(
            item.status
        )

        if show_boxes:

            draw.rectangle(
                (
                    box.x1,
                    box.y1,
                    box.x2 - 1,
                    box.y2 - 1,
                ),
                outline=style["color"],
                width=thickness,
            )

        pieces = []

        if show_labels:

            pieces.append(
                style["label"]
            )

        if show_confidence:

            pieces.append(
                f"{item.confidence:.0%}"
            )

        label = " ".join(
            pieces
        )

        if not label:

            continue

        text_width = draw.textlength(
            label,
            font_size=font_size,
        )

        left = max(
            0,
            min(
                box.x1,
                int(
                    canvas.width
                    - text_width
                    - 10
                ),
            ),
        )

        top = max(
            0,
            box.y1
            - font_size
            - 9,
        )

        bottom = min(
            canvas.height,
            top + font_size + 8,
        )

        right = min(
            canvas.width,
            left + text_width + 10,
        )

        draw.rectangle(
            (
                left,
                top,
                right,
                bottom,
            ),
            fill=style["background"],
        )

        draw.text(
            (
                left + 5,
                top + 2,
            ),
            label,
            fill="#222920",
            font_size=font_size,
        )

    return canvas


def panel_title(title):

    st.html(
        f'<h3 class="ts-panel-title">'
        f'{escape(title)}'
        f'</h3>'
    )


def image_panel(
    title,
    image=None,
    caption=None,
    *,
    empty_title="No result yet",
):

    key = (
        title.lower()
        .replace(" ", "_")
    )

    with st.container(
        border=True,
        key=f"card_media_{key}",
    ):

        panel_title(title)

        if image is None:

            empty(
                empty_title,
                caption
                or "Run analysis to display the output.",
                compact=True,
            )

        else:

            st.image(
                image,
                width="stretch",
            )

            if caption:

                st.caption(caption)
