import pandas as pd
import streamlit as st
from components.headers import heading, section
from components.performance import performance_cards
from services.dataset_service import MANIFEST_RELATIVE, load_approved_manifest
from services.session_service import context
from utils.resources import resource_path

settings, mode = context()
heading('ServeSight AI', 'Restaurant table detection and image processing', mode, featured=True)
try:
    summary = pd.read_csv(resource_path('results/phase1_v2/metrics/dataset_summary.csv'))
    classes = pd.read_csv(resource_path('results/phase1_v2/metrics/class_counts.csv'))
    approved = load_approved_manifest(resource_path(MANIFEST_RELATIVE))
except Exception as error:
    st.error(f'Dataset statistics unavailable: {error}')
    st.stop()
for col, (label, value) in zip(st.columns(4), [('Indexed images', f"{summary['images'].sum():,}"), ('Approved images', f'{len(approved):,}'), ('Source datasets', summary['dataset'].nunique()), ('Source annotations', f"{classes['annotations'].sum():,}")]):
    col.metric(label, value)
section('Table recognition categories')
for col, status, description in zip(st.columns(3), ['occupied','unoccupied-clean','unoccupied-dirty'], ['Currently in use.', 'Ready for customers.', 'Requires cleaning.']):
    style = settings.statuses[status]
    with col:
        with st.container(border=True):
            st.html(f'<div style="border-left:4px solid {style["color"]};padding:8px 12px"><strong>{style["label"]}</strong><p>{description}</p></div>')
section('Dataset distribution')
a,b = st.columns(2)
with a:
    st.markdown('**Source datasets**')
    chart = summary.assign(dataset=summary['dataset'].str.replace('_',' ').str.title())
    st.bar_chart(chart.set_index('dataset')['images'], horizontal=True, color='#326449', height=220)
with b:
    st.markdown('**Approved splits**')
    counts = approved['assigned_split'].value_counts().reindex(['train','valid','test']).fillna(0)
    counts.index = ['Training','Validation','Testing']
    st.bar_chart(counts, color='#B79865', height=220)
section('Final system performance')
with st.container(border=True):
    try:
        performance_cards()
    except Exception as error:
        st.info(f'Adaptive results unavailable: {error}')
    st.page_link('views/evaluation.py', label='View model evaluation', icon=':material/analytics:')
