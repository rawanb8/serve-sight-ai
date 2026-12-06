import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import draw
from components.headers import heading
from services.session_service import context
from utils.resources import resource_path


GREEN = "#326449"
GOLD = "#B79865"
RED = "#9F4538"


EXPERIMENTS = {
    "Image preprocessing": (
        "Phase 2",
        "phase2/v2/preprocessing/preprocessing_summary.csv",
        "How do preprocessing techniques change image properties?",
    ),
    "Detector comparison": (
        "Phase 3",
        "phase3/outputs/20261204_corrected_phase3/yolo_validation_comparison.csv",
        "Which detector input policy performs better on validation data?",
    ),
    "Corruption robustness": (
        "Phase 4",
        "phase4/outputs/20261204_011827_962523/robustness/robustness_metrics.csv",
        "How does image degradation affect detector performance?",
    ),
    "Targeted restoration": (
        "Phase 4b",
        "phase4b/outputs/20261204_095212_032740/robustness/historical_paired_comparison.csv",
        "Can selected restoration operations recover lost performance?",
    ),
    "Adaptive routing": (
        "Phase 4c",
        "phase4c/outputs/20261204_112431_834520/robustness/gate_selection.csv",
        "How does the routing gate affect restoration performance?",
    ),
}


METRIC_LABELS = {
    "brightness": "Brightness",
    "contrast": "Contrast",
    "lap_var": "Laplacian variance",
    "edge_density": "Edge density",
    "clipping": "Clipped pixels",
    "ssim": "SSIM",
    "mAP50": "mAP@0.50",
    "mAP50_95": "mAP@0.50–0.95",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_F1": "Macro F1",
    "ms_per_image": "Time per image (ms)",
    "precision": "Precision",
    "recall": "Recall",
    "F1": "F1 score",
    "AP50": "AP@0.50",
    "AP50_95": "AP@0.50–0.95",
    "dirty_recall": "Dirty-table recall",
    "dirty_F1": "Dirty-table F1",
    "small_recall": "Small-object recall",
}


def label(value):

    return METRIC_LABELS.get(
        value,
        str(value).replace("_", " ").title(),
    )


@st.cache_data(
    show_spinner=False,
    max_entries=12,
)
def read_recorded_csv(
    path,
    revision,
    size,
):

    return pd.read_csv(path)


def metric_selector(options, key):

    return st.selectbox(
        "Measurement",
        options,
        format_func=label,
        key=key,
    )


def grouped_chart(
    frame,
    category,
    before,
    after,
    names,
):

    chart = go.Figure()

    chart.add_bar(
        x=frame[category],
        y=frame[before],
        name=names[0],
        marker_color=GOLD,
    )

    chart.add_bar(
        x=frame[category],
        y=frame[after],
        name=names[1],
        marker_color=GREEN,
    )

    chart.update_layout(
        barmode="group",
        legend=dict(
            orientation="h",
            y=1.12,
        ),
    )

    chart.update_yaxes(
        tickformat=".0%",
        range=[0, 1],
    )

    return chart


settings, mode = context()

heading(
    "Experiment Studio",
    "Compare the recorded research experiments.",
    mode,
)


experiment = st.selectbox(
    "Experiment",
    list(EXPERIMENTS),
    format_func=lambda name: (
        f"{EXPERIMENTS[name][0]} · {name}"
    ),
)


phase, relative, question = (
    EXPERIMENTS[experiment]
)


try:

    path = resource_path(relative)

    frame = read_recorded_csv(
        str(path),
        path.stat().st_mtime_ns,
        path.stat().st_size,
    )

except Exception as error:

    st.error(
        f"Experiment unavailable: {error}"
    )

    st.stop()


st.markdown(
    f"### {experiment}"
)

st.caption(
    question
)


controls, visual = st.columns(
    [1, 2.7],
    gap="medium",
)


with controls:

    with st.container(border=True):

        st.markdown(
            "#### Chart settings"
        )

        if experiment == "Image preprocessing":

            metric = metric_selector(
                [
                    "brightness",
                    "contrast",
                    "lap_var",
                    "edge_density",
                    "clipping",
                    "ssim",
                ],
                "phase2_metric",
            )

            available = (
                frame["configuration"].tolist()
            )

            chosen = st.multiselect(
                "Configurations",
                available,
                default=available,
            )

            subset = frame[
                frame["configuration"].isin(
                    chosen
                )
            ].copy()


        elif experiment == "Detector comparison":

            metric = metric_selector(
                [
                    "mAP50",
                    "mAP50_95",
                    "macro_precision",
                    "macro_recall",
                    "macro_F1",
                    "ms_per_image",
                ],
                "phase3_metric",
            )

            subset = frame.copy()


        elif experiment == "Corruption robustness":

            metric = metric_selector(
                [
                    "mAP50",
                    "mAP50_95",
                    "macro_F1",
                    "dirty_recall",
                ],
                "robustness_metric",
            )

            subset = frame[
                frame["metric"] == metric
            ].copy()

            if "model" in subset.columns:

                models = sorted(
                    subset["model"].unique()
                )

                model = st.selectbox(
                    "Model",
                    models,
                    index=(
                        models.index("YOLO")
                        if "YOLO" in models
                        else 0
                    ),
                )

                subset = subset[
                    subset["model"] == model
                ]

            corruptions = sorted(
                subset["corruption"].unique()
            )

            selected = st.multiselect(
                "Corruptions",
                corruptions,
                default=corruptions,
            )

            subset = subset[
                subset["corruption"].isin(
                    selected
                )
            ].copy()

            subset["Condition"] = (
                subset["corruption"]
                .str.replace("_", " ")
                + " · "
                + subset["severity"]
            )


        elif experiment == "Targeted restoration":

            metric = metric_selector(
                [
                    "mAP50",
                    "mAP50_95",
                    "macro_F1",
                    "dirty_F1",
                    "small_recall",
                ],
                "restoration_metric",
            )

            conditions = sorted(
                frame["kind"].unique()
            )

            selected = st.multiselect(
                "Corruptions",
                conditions,
                default=conditions,
            )

            subset = frame[
                frame["kind"].isin(
                    selected
                )
            ].copy()

            subset["Condition"] = (
                subset["kind"]
                .str.replace("_", " ")
                + " · "
                + subset["severity"]
            )


        else:

            metric = "combined_gain"

            subset = frame.copy()

            st.caption(
                "Validation gate calibration."
            )

            st.metric(
                "Frozen gate",
                "0.50",
            )


with visual:

    if subset.empty:

        st.info(
            "Select at least one configuration."
        )

    else:

        with st.container(border=True):

            if experiment == "Image preprocessing":

                chart = go.Figure(
                    go.Bar(
                        x=subset["configuration"],
                        y=subset[metric],
                        marker_color=[
                            GOLD
                            if value == "Baseline"
                            else GREEN
                            for value in
                            subset["configuration"]
                        ],
                    )
                )

                chart.update_yaxes(
                    title=label(metric),
                )

                st.caption(
                    "Recorded Phase 2 image-quality measurements."
                )


            elif experiment == "Detector comparison":

                chart = go.Figure(
                    go.Bar(
                        x=subset["model"],
                        y=subset[metric],
                        marker_color=[GOLD, GREEN],
                    )
                )

                chart.update_yaxes(
                    title=label(metric),
                )

                if metric != "ms_per_image":

                    chart.update_yaxes(
                        tickformat=".0%",
                        range=[0, 1],
                    )

                st.caption(
                    "Leakage-reviewed validation split."
                )


            elif experiment == "Corruption robustness":

                chart = grouped_chart(
                    subset,
                    "Condition",
                    "baseline",
                    "score",
                    ["Original", "Corrupted"],
                )

                chart.update_yaxes(
                    title=label(metric)
                )


            elif experiment == "Targeted restoration":

                chart = grouped_chart(
                    subset,
                    "Condition",
                    f"{metric}_before",
                    f"{metric}_after",
                    [
                        "Before restoration",
                        "After restoration",
                    ],
                )

                chart.update_yaxes(
                    title=label(metric)
                )

                gains = (
                    subset[f"{metric}_after"]
                    - subset[f"{metric}_before"]
                ) * 100

                a, b = st.columns(2)

                a.metric(
                    "Mean gain",
                    f"{gains.mean():+.2f} pp",
                )

                b.metric(
                    "Best condition gain",
                    f"{gains.max():+.2f} pp",
                )


            else:

                chart = go.Figure(
                    go.Scatter(
                        x=subset["gate"],
                        y=subset["combined_gain"],
                        mode="lines+markers",
                        line=dict(
                            color=GREEN,
                            width=3,
                        ),
                        marker=dict(
                            size=9,
                        ),
                    )
                )

                chart.add_vline(
                    x=0.50,
                    line_dash="dash",
                    line_color=GOLD,
                )

                chart.update_xaxes(
                    title="Router gate",
                )

                chart.update_yaxes(
                    title="Combined gain",
                    tickformat=".1%",
                )

            draw(
                chart,
                390,
                dict(
                    l=55,
                    r=20,
                    t=45,
                    b=95,
                ),
            )


INTERPRETATIONS = {
    "Image preprocessing":
        "Image enhancement changes brightness, contrast "
        "and structural measurements. These changes do "
        "not independently establish detection improvement.",

    "Detector comparison":
        "Model selection is based on validation results. "
        "The historical test is reported separately.",

    "Corruption robustness":
        "Synthetic degradation reveals sensitivity to "
        "noise, brightness changes, blur and resolution loss.",

    "Targeted restoration":
        "Restoration may recover performance under specific "
        "corruptions, but improvements are not universal.",

    "Adaptive routing":
        "The frozen gate was selected using validation "
        "calibration and guardrail criteria. Router scores "
        "are not calibrated probabilities.",
}


st.markdown("#### Interpretation")

st.write(
    INTERPRETATIONS[experiment]
)


with st.expander(
    "Recorded experiment data"
):

    st.dataframe(
        subset.round(5),
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        "Download experiment CSV",
        subset.to_csv(index=False),
        file_name=(
            experiment.lower()
            .replace(" ", "_")
            + ".csv"
        ),
        mime="text/csv",
    )


