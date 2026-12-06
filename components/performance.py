"""Comparable Phase 4c recorded calibration metrics."""
import json
import pandas as pd
import streamlit as st
from utils.resources import resource_path

BASE = 'phase4/outputs/20261204_011827_962523/'
ADAPT = 'phase4c/outputs/20261204_112431_834520/'


def historical():
    return json.loads(resource_path(BASE + 'final_system_metrics.json').read_text(encoding='utf-8'))


def comparison():
    frame = pd.read_csv(resource_path(ADAPT + 'robustness/gate_selection.csv'))
    original = frame.loc[frame['gate'].eq(1.01)].iloc[0]
    adaptive = frame.loc[frame['gate'].eq(0.50)].iloc[0]
    return pd.DataFrame([
        {'Metric': label, 'Original': float(original[key]), 'Adaptive': float(adaptive[key])}
        for key, label in [('corrupted_mAP50','mAP50'), ('corrupted_mAP50_95','mAP50–95'), ('corrupted_macro_F1','Macro F1'), ('corrupted_dirty_F1','Dirty-table F1'), ('corrupted_dirty_recall','Dirty-table recall'), ('corrupted_small_recall','Small-object recall')]
    ])


def performance_cards():
    data = comparison().set_index('Metric')
    st.caption('Phase 4c · Synthetic corruption · Validation calibration subset')
    for col, metric in zip(st.columns(3), ['mAP50', 'Macro F1', 'Dirty-table F1']):
        before, after = data.loc[metric, ['Original', 'Adaptive']]
        with col:
            st.metric(metric, f'{after:.1%}', f'{(after-before)*100:+.2f} pp')
            st.caption(f'Without restoration: {before:.1%}')
    st.caption('Same detector and evaluation conditions. Adaptive restoration improved these recorded scores; this is not a new independent test.')
