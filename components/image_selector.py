import streamlit as st
from pathlib import Path
from services.dataset_service import (
    MANIFEST_RELATIVE, available_manifest_rows, image_and_label_paths,
    load_approved_manifest, load_rgb_image,
)
from utils.resources import resource_path, resolve_data_root

SPLITS = {'train': 'Training', 'valid': 'Validation', 'test': 'Testing'}


@st.cache_data(show_spinner=False, max_entries=4)
def cached_manifest(path, modified, size):
    return load_approved_manifest(Path(path))


def approved_data():
    root, source = resolve_data_root()
    if root is None:
        st.error(source)
        st.stop()
    try:
        path = resource_path(MANIFEST_RELATIVE)
        data = cached_manifest(str(path), path.stat().st_mtime_ns, path.stat().st_size).copy()
        data['friendly_id'] = [f'Image {i + 1:04d}' for i in range(len(data))]
        data['assigned_split'] = data['assigned_split'].astype(str).str.lower()
        return root, available_manifest_rows(data, root)
    except Exception as error:
        st.error(f'Dataset unavailable: {error}')
        st.stop()


def friendly_label(row):
    return f"{row['friendly_id']} · {SPLITS.get(row['assigned_split'], row['assigned_split'])}"


def select_image(key):
    root, data = approved_data()
    current_uid = st.session_state.get('selected_dataset_image')
    widget = f'{key}_image'
    previous_key = f'{key}_previous_uid'
    dataset_key, split_key = f'{key}_dataset', f'{key}_split'
    datasets = ['All datasets', *sorted(data['dataset'].unique())]
    splits = ['All splits', 'train', 'valid', 'test']
    # When arriving from another page, reveal the shared selection rather than silently choosing another image.
    if st.session_state.get(previous_key) != current_uid and current_uid in set(data['image_uid'].astype(str)):
        selected = data.loc[data['image_uid'].astype(str).eq(current_uid)].iloc[0]
        if st.session_state.get(dataset_key, 'All datasets') not in ('All datasets', selected['dataset']):
            st.session_state[dataset_key] = 'All datasets'
        if st.session_state.get(split_key, 'All splits') not in ('All splits', selected['assigned_split']):
            st.session_state[split_key] = 'All splits'
    dataset = st.selectbox('Dataset', datasets, format_func=lambda x: x.replace('_',' ').title(), key=dataset_key)
    split = st.selectbox('Split', splits, format_func=lambda x: SPLITS.get(x,x), key=split_key)
    filtered = data
    if dataset != 'All datasets':
        filtered = filtered[filtered['dataset'].eq(dataset)]
    if split != 'All splits':
        filtered = filtered[filtered['assigned_split'].eq(split)]
    if filtered.empty:
        st.info('No available images match these filters.')
        st.stop()
    rows = {str(row['image_uid']): row for _, row in filtered.iterrows()}
    options = list(rows)
    if st.session_state.get(widget) not in rows or st.session_state.get(previous_key) != current_uid:
        st.session_state[widget] = current_uid if current_uid in rows else options[0]
    uid = st.selectbox('Image', options, format_func=lambda x: friendly_label(rows[x]), key=widget)
    st.session_state['selected_dataset_image'] = uid
    st.session_state[previous_key] = uid
    row = rows[uid]
    try:
        image_path, label_path = image_and_label_paths(root, row)
        image = load_rgb_image(image_path)
    except Exception as error:
        st.error(f'Image could not be loaded: {error}')
        st.stop()
    st.caption(f'{image.width} × {image.height} px · RGB')
    return row, image, image_path, label_path
