import streamlit as st

from components.headers import heading, section
from services.dataset_service import (MANIFEST_RELATIVE, annotate_ground_truth,
                                     available_manifest_rows, image_and_label_paths,
                                     load_approved_manifest, load_rgb_image,
                                     read_yolo_annotations)
from services.session_service import context
from utils.resources import resource_path, resolve_data_root


@st.cache_data(show_spinner="Reading approved image manifest…", max_entries=3)
def manifest_table(path: str, modified: int, size: int):
    return load_approved_manifest(resource_path(MANIFEST_RELATIVE))


settings, mode = context()
heading("Dataset explorer", "Browse leakage-reviewed images and their original YOLO annotations.", mode)
root, source = resolve_data_root()
st.caption(f"Resource source: {source}")

if root is None:
    st.error(source)
    st.stop()

try:
    manifest_path = resource_path(MANIFEST_RELATIVE)
    data = available_manifest_rows(
        manifest_table(str(manifest_path), manifest_path.stat().st_mtime_ns,
                       manifest_path.stat().st_size),
        root,
    )
except (OSError, ValueError, UnicodeError) as error:
    st.error(f"Approved dataset manifest could not be loaded: {error}")
    st.stop()

section("Approved dataset images")
filter_columns = st.columns(3)
with filter_columns[0]:
    dataset = st.selectbox("Dataset", ["All datasets", *sorted(data["dataset"].unique())])
with filter_columns[1]:
    split = st.selectbox("Leakage-resolved split", ["All splits", "train", "valid", "test"])
filtered = data
if dataset != "All datasets":
    filtered = filtered[filtered["dataset"] == dataset]
if split != "All splits":
    filtered = filtered[filtered["assigned_split"].str.lower() == split]
page_size = 40
page_count = max(1, (len(filtered) + page_size - 1) // page_size)
with filter_columns[2]:
    page_number = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1)
page_rows = filtered.iloc[(page_number - 1) * page_size:page_number * page_size]
st.caption(f"{len(filtered):,} approved records · page {page_number} of {page_count}. "
           "Split labels use `assigned_split` from the leakage-resolution manifest.")

if page_rows.empty:
    st.info("No approved images match these filters.")
    st.stop()

labels = [
    f"{row.image_uid} · {row.assigned_split}"
    for row in page_rows.itertuples(index=False)
]
selected_index = st.selectbox("Image identifier", range(len(labels)),
                              format_func=lambda index: labels[index], key="dataset_image_choice")
row = page_rows.iloc[selected_index]
try:
    image_path, label_path = image_and_label_paths(root, row)
    image = load_rgb_image(image_path)
    annotations = read_yolo_annotations(label_path, image.size)
except (OSError, ValueError) as error:
    st.error(f"Could not load the selected project image or annotation: {error}")
    st.stop()

st.session_state["selected_dataset_image"] = str(row["image_uid"])
image_column, details_column = st.columns([1.5, 1], gap="medium")
with image_column:
    st.image(annotate_ground_truth(image, annotations), caption="Ground truth · source dataset annotation",
             width="stretch")
with details_column:
    st.markdown(f"**Image ID**  \n`{row['image_uid']}`")
    st.markdown(f"**Source split → approved split**  \n{row.get('original_split', 'unknown')} → {row['assigned_split']}")
    st.markdown(f"**Source file**  \n`{image_path.name}`")
    st.markdown(f"**Image size**  \n{image.width} × {image.height} px")
    st.markdown(f"**Ground-truth objects**  \n{len(annotations)}")
    if annotations:
        counts = {}
        for item in annotations:
            counts[item["class_name"]] = counts.get(item["class_name"], 0) + 1
        st.json(counts)
    if st.button("Run actual model on this image", type="primary", width="stretch"):
        st.session_state["selected_dataset_image"] = str(row["image_uid"])
        st.switch_page("views/live_detection.py")

with st.expander("Annotation rows"):
    st.dataframe([{"class_id": item["class_id"], "class_name": item["class_name"],
                   "x1": item["box"][0], "y1": item["box"][1],
                   "x2": item["box"][2], "y2": item["box"][3]} for item in annotations],
                 hide_index=True, width="stretch")
