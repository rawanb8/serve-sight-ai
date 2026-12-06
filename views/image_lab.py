
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from components.headers import heading
from components.image_selector import select_image
from core.preprocessing import (
    adaptive_gamma,
    gamma_correct,
    image_quality_metrics,
)
from services.session_service import context


METHODS = [
    "Baseline",
    "Gamma correction",
    "Adaptive gamma",
    "Percentile stretching",
    "CLAHE",
    "Gaussian blur",
    "Median filter",
    "Canny edge detection",
]

DESCRIPTIONS = {
    "Baseline": "Preserves the original pixels.",
    "Gamma correction": "Adjusts image brightness nonlinearly.",
    "Adaptive gamma": "Brightens images when the exposure rule is satisfied.",
    "Percentile stretching": "Expands the luminance intensity range.",
    "CLAHE": "Enhances local contrast.",
    "Gaussian blur": "Smooths intensity variations and noise.",
    "Median filter": "Reduces impulse noise while preserving edges.",
    "Canny edge detection": "Extracts significant intensity boundaries.",
}


def parameters(method, key):

    if method in (
        "Gamma correction",
        "Adaptive gamma",
    ):

        return {
            "gamma": st.slider(
                "Gamma",
                0.1, 2.0, 0.7, 0.05,
                key=f"{key}_gamma",
            )
        }

    if method == "Percentile stretching":

        low, high = st.slider(
            "Intensity percentiles",
            0, 100, (1, 99),
            key=f"{key}_percentiles",
        )

        return {
            "low": low,
            "high": high,
        }

    if method == "CLAHE":

        return {
            "clip": st.slider(
                "Clip limit",
                1.0, 5.0, 2.0, 0.1,
                key=f"{key}_clip",
            ),
            "grid": st.selectbox(
                "Tile grid",
                [4, 8, 16],
                index=1,
                format_func=lambda n: f"{n} × {n}",
                key=f"{key}_grid",
            ),
        }

    if method in (
        "Gaussian blur",
        "Median filter",
    ):

        values = {
            "kernel": st.selectbox(
                "Kernel size",
                [3, 5, 7, 9],
                format_func=lambda n: f"{n} × {n}",
                key=f"{key}_kernel",
            )
        }

        if method == "Gaussian blur":

            values["sigma"] = st.slider(
                "Sigma",
                0.0, 5.0, 0.0, 0.1,
                key=f"{key}_sigma",
            )

        return values

    if method == "Canny edge detection":

        low, high = st.slider(
            "Edge thresholds",
            0, 255, (50, 150),
            key=f"{key}_thresholds",
        )

        return {
            "low": low,
            "high": high,
        }

    return {}


def process(rgb, method, params):

    details = {}

    if method == "Baseline":

        output = rgb.copy()

    elif method == "Gamma correction":

        output = gamma_correct(
            rgb,
            params["gamma"],
        )

    elif method == "Adaptive gamma":

        output, details = adaptive_gamma(
            rgb,
            params["gamma"],
        )

    elif method == "Percentile stretching":

        if params["low"] >= params["high"]:
            raise ValueError(
                "The lower percentile must be below the upper percentile."
            )

        lab = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2LAB,
        )

        luminance = lab[:, :, 0].astype(
            np.float32
        )

        low, high = np.percentile(
            luminance,
            [
                params["low"],
                params["high"],
            ],
        )

        if high <= low:

            output = rgb.copy()

        else:

            lab[:, :, 0] = np.clip(
                (luminance - low)
                * 255 / (high - low),
                0, 255,
            ).astype(np.uint8)

            output = cv2.cvtColor(
                lab,
                cv2.COLOR_LAB2RGB,
            )

    elif method == "CLAHE":

        lab = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2LAB,
        )

        grid = params["grid"]

        clahe = cv2.createCLAHE(
            clipLimit=params["clip"],
            tileGridSize=(grid, grid),
        )

        lab[:, :, 0] = clahe.apply(
            lab[:, :, 0]
        )

        output = cv2.cvtColor(
            lab,
            cv2.COLOR_LAB2RGB,
        )

    elif method == "Gaussian blur":

        kernel = params["kernel"]

        output = cv2.GaussianBlur(
            rgb,
            (kernel, kernel),
            params["sigma"],
        )

    elif method == "Median filter":

        output = cv2.medianBlur(
            rgb,
            params["kernel"],
        )

    elif method == "Canny edge detection":

        if params["low"] >= params["high"]:
            raise ValueError(
                "The lower Canny threshold must be below the upper threshold."
            )

        gray = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2GRAY,
        )

        edges = cv2.Canny(
            gray,
            params["low"],
            params["high"],
        )

        output = cv2.cvtColor(
            edges,
            cv2.COLOR_GRAY2RGB,
        )

    else:

        raise ValueError(
            f"Unknown operation: {method}"
        )

    if (
        output.shape != rgb.shape
        or output.dtype != np.uint8
    ):

        raise ValueError(
            "Processing must preserve RGB uint8 dimensions."
        )

    return output, details


def ssim(original, processed):

    x = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2GRAY,
    ).astype(np.float64)

    y = cv2.cvtColor(
        processed,
        cv2.COLOR_RGB2GRAY,
    ).astype(np.float64)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mx = cv2.GaussianBlur(
        x, (11, 11), 1.5
    )

    my = cv2.GaussianBlur(
        y, (11, 11), 1.5
    )

    vx = np.maximum(
        cv2.GaussianBlur(
            x * x, (11, 11), 1.5
        ) - mx * mx,
        0,
    )

    vy = np.maximum(
        cv2.GaussianBlur(
            y * y, (11, 11), 1.5
        ) - my * my,
        0,
    )

    covariance = (
        cv2.GaussianBlur(
            x * y, (11, 11), 1.5
        ) - mx * my
    )

    value = (
        (2 * mx * my + c1)
        * (2 * covariance + c2)
    ) / (
        (mx * mx + my * my + c1)
        * (vx + vy + c2)
    )

    return float(value.mean())


def psnr(original, processed):

    mse = np.mean(
        (
            original.astype(np.float64)
            - processed.astype(np.float64)
        ) ** 2
    )

    if mse == 0:

        return float("inf")

    return float(
        10 * np.log10(255 ** 2 / mse)
    )


def png_bytes(rgb):

    buffer = BytesIO()

    Image.fromarray(rgb).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def add_operation(method):

    st.session_state["lab_counter"] += 1

    st.session_state["lab_operations"].append({
        "id": st.session_state["lab_counter"],
        "method": method,
    })


def move_operation(index, offset):

    operations = st.session_state[
        "lab_operations"
    ]

    target = index + offset

    if 0 <= target < len(operations):

        operations[index], operations[target] = (
            operations[target],
            operations[index],
        )


def remove_operation(index):

    st.session_state[
        "lab_operations"
    ].pop(index)


def reset_pipeline():

    st.session_state[
        "lab_operations"
    ] = []

    st.session_state.pop(
        "lab_result_v3",
        None,
    )


settings, mode = context()

heading(
    "Image Processing Lab",
    "Apply image transformations and inspect their effects.",
    mode,
)

st.session_state.setdefault(
    "lab_operations", []
)

st.session_state.setdefault(
    "lab_counter", 0
)

controls, workspace = st.columns(
    [1, 2.4],
    gap="medium",
)


with controls:

    with st.container(border=True):

        st.markdown("#### Input image")

        row, image, image_path, label_path = (
            select_image("processing_lab")
        )

        uid = str(row["image_uid"])

        original = np.asarray(
            image,
            dtype=np.uint8,
        )

    with st.container(border=True):

        st.markdown("#### Processing pipeline")

        processing_mode = st.radio(
            "Configuration",
            [
                "Single operation",
                "Custom pipeline",
            ],
        )

        pipeline_steps = []

        if processing_mode == "Single operation":

            method = st.selectbox(
                "Operation",
                METHODS,
            )

            st.caption(
                DESCRIPTIONS[method]
            )

            pipeline_steps.append({
                "method": method,
                "params": parameters(
                    method,
                    f"single_{method}",
                ),
            })

        else:

            new_method = st.selectbox(
                "Add operation",
                METHODS,
                key="new_lab_operation",
            )

            st.button(
                "Add to pipeline",
                icon=":material/add:",
                width="stretch",
                on_click=add_operation,
                args=(new_method,),
            )

            operations = st.session_state[
                "lab_operations"
            ]

            for index, operation in enumerate(
                operations
            ):

                method = operation["method"]
                stage_id = operation["id"]

                with st.expander(
                    f"{index + 1}. {method}",
                    expanded=True,
                ):

                    st.caption(
                        DESCRIPTIONS[method]
                    )

                    params = parameters(
                        method,
                        f"stage_{stage_id}",
                    )

                    pipeline_steps.append({
                        "method": method,
                        "params": params,
                    })

                    a, b, c = st.columns(3)

                    a.button(
                        "↑",
                        key=f"move_up_{stage_id}",
                        disabled=index == 0,
                        on_click=move_operation,
                        args=(index, -1),
                        help="Move operation up",
                    )

                    b.button(
                        "↓",
                        key=f"move_down_{stage_id}",
                        disabled=(
                            index == len(operations) - 1
                        ),
                        on_click=move_operation,
                        args=(index, 1),
                        help="Move operation down",
                    )

                    c.button(
                        "×",
                        key=f"remove_{stage_id}",
                        on_click=remove_operation,
                        args=(index,),
                        help="Remove operation",
                    )

            if not operations:

                st.caption(
                    "Add operations to build your pipeline."
                )

        run = st.button(
            "Run processing",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            disabled=not pipeline_steps,
        )

        st.button(
            "Reset output",
            icon=":material/restart_alt:",
            width="stretch",
            on_click=reset_pipeline,
        )


fingerprint = (
    uid,
    repr(pipeline_steps),
)


if run:

    try:

        with st.spinner("Processing image..."):

            start = perf_counter()

            processed = original.copy()

            stages = []

            for operation in pipeline_steps:

                stage_start = perf_counter()

                processed, details = process(
                    processed,
                    operation["method"],
                    operation["params"],
                )

                stages.append({
                    "method": operation["method"],
                    "params": operation["params"],
                    "image": processed.copy(),
                    "details": details,
                    "time": (
                        perf_counter() - stage_start
                    ) * 1000,
                })

            st.session_state["lab_result_v3"] = {
                "uid": uid,
                "fingerprint": fingerprint,
                "output": processed,
                "stages": stages,
                "elapsed": (
                    perf_counter() - start
                ) * 1000,
            }

    except Exception as error:

        st.error(
            f"Processing failed: {error}"
        )


result = st.session_state.get(
    "lab_result_v3"
)

if result and result["uid"] != uid:

    result = None


output = (
    result["output"]
    if result
    else original.copy()
)


with workspace:

    with st.container(border=True):

        st.markdown("#### Image comparison")

        before, after = st.columns(2)

        with before:

            st.markdown("**Original**")

            st.image(
                original,
                width="stretch",
            )

            st.caption(
                f"{image.width} × {image.height} px"
            )

        with after:

            st.markdown("**Output**")

            st.image(
                output,
                width="stretch",
            )

            st.caption(
                "Final processed image"
                if result
                else "No processing applied"
            )

        if result:

            if (
                result["fingerprint"]
                != fingerprint
            ):

                st.info(
                    "Settings changed. Run processing "
                    "to update the displayed result."
                )

            a, b, c = st.columns(3)

            a.metric(
                "Operations",
                len(result["stages"]),
            )

            b.metric(
                "Processing time",
                f"{result['elapsed']:.1f} ms",
            )

            c.metric(
                "Format",
                "RGB uint8",
            )

    stages_tab, quality_tab, histogram_tab = (
    st.tabs([
        "Processing stages",
        "Quality metrics",
        "Histograms",
    ])
)


    with stages_tab:

        if result:

            st.caption(
                "Each operation receives the output "
                "of the previous operation."
            )

            for index, stage in enumerate(
                result["stages"],
                start=1,
            ):

                with st.container(border=True):

                    left, right = st.columns(
                        [1.6, 1]
                    )

                    with left:

                        st.image(
                            stage["image"],
                            width="stretch",
                        )

                    with right:

                        st.markdown(
                            f"**{index}. {stage['method']}**"
                        )

                        st.caption(
                            DESCRIPTIONS[
                                stage["method"]
                            ]
                        )

                        st.write(
                            f"{stage['time']:.2f} ms"
                        )

                        for key, value in (
                            stage["params"].items()
                        ):

                            st.write(
                                f"{key.title()}: {value}"
                            )

                        if stage["details"]:

                            with st.expander(
                                "Exposure decision"
                            ):

                                st.json(
                                    stage["details"]
                                )

        else:

            st.caption(
                "Run the pipeline to view "
                "every intermediate image."
            )


    with quality_tab:

        original_metrics = (
            image_quality_metrics(original)
        )

        output_metrics = (
            image_quality_metrics(output)
        )

        names = {
            "brightness": "Brightness",
            "contrast": "Contrast",
            "laplacian_variance": "Laplacian variance",
            "edge_density": "Edge density",
            "clipping": "Clipped pixels",
        }

        rows = []

        for key, value in (
            original_metrics.items()
        ):

            updated = output_metrics[key]

            multiplier = (
                100
                if key in {
                    "edge_density",
                    "clipping",
                }
                else 1
            )

            name = names[key]

            if multiplier == 100:

                name += " (%)"

            rows.append({
                "Measurement": name,
                "Original": value * multiplier,
                "Processed": updated * multiplier,
                "Change": (
                    updated - value
                ) * multiplier,
            })

        metrics_df = pd.DataFrame(
            rows
        )

        st.dataframe(
            metrics_df.round(3),
            hide_index=True,
            width="stretch",
        )

        similarity = ssim(
            original, output
        )

        signal_ratio = psnr(
            original, output
        )

        a, b = st.columns(2)

        a.metric(
            "Grayscale SSIM",
            f"{similarity:.4f}",
        )

        b.metric(
            "RGB PSNR",
            "∞ dB"
            if np.isinf(signal_ratio)
            else f"{signal_ratio:.2f} dB",
        )

        with st.expander(
            "Measurement definitions"
        ):

            st.markdown(
                """
- **Brightness:** mean grayscale intensity.
- **Contrast:** grayscale standard deviation.
- **Laplacian variance:** sensitivity to edges and fine detail.
- **Edge density:** percentage of Canny edge pixels.
- **Clipping:** percentage of pixels at intensity 0 or 255.
- **SSIM:** grayscale structural similarity to the original.
- **PSNR:** pixel-level similarity to the original.
                """
            )

        st.caption(
            "These measurements describe image changes, "
            "not object detection accuracy."
        )


    with histogram_tab:

        x = cv2.cvtColor(
            original,
            cv2.COLOR_RGB2GRAY,
        )

        y = cv2.cvtColor(
            output,
            cv2.COLOR_RGB2GRAY,
        )

        histogram = pd.DataFrame({
            "Original": np.bincount(
                x.ravel(),
                minlength=256,
            ),
            "Processed": np.bincount(
                y.ravel(),
                minlength=256,
            ),
        })

        histogram.index.name = (
            "Intensity"
        )

        st.line_chart(
            histogram,
            color=[
                "#B79865",
                "#326449",
            ],
        )




if result:

    with st.container(border=True):

        st.markdown("#### Export results")

        a, b = st.columns(2)

        a.download_button(
            "Download processed image",
            png_bytes(output),
            file_name="processed_image.png",
            mime="image/png",
            width="stretch",
        )

        export = metrics_df.copy()

        b.download_button(
            "Download measurements",
            export.to_csv(index=False),
            file_name="image_measurements.csv",
            mime="text/csv",
            width="stretch",
        )
