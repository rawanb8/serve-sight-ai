import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components.headers import heading
from components.charts import draw
from components.performance import comparison, historical, performance_cards, BASE, ADAPT
from services.session_service import context
from utils.resources import resource_path
import json

settings, mode = context()
heading('Model Evaluation', 'Final YOLO detector with adaptive preprocessing', mode)
try:
    data = historical()
    frame = comparison()
except Exception as error:
    st.error(f'Evaluation unavailable: {error}')
    st.stop()
with st.container(border=True):
    performance_cards()
chart = go.Figure()
for key, color in [('Original','#B79865'), ('Adaptive','#326449')]:
    chart.add_bar(x=frame['Metric'], y=frame[key], name='Without restoration' if key=='Original' else 'Adaptive restoration', marker_color=color)
chart.update_layout(barmode='group', legend=dict(orientation='h', y=1.12))
chart.update_yaxes(tickformat='.0%', range=[0,1], title='Score')
draw(chart, 350, dict(l=55,r=15,t=45,b=80))
with st.expander('Clean-image calibration comparison'):
    gates = pd.read_csv(resource_path(ADAPT+'robustness/gate_selection.csv'))
    before = gates.loc[gates['gate'].eq(1.01)].iloc[0]
    after = gates.loc[gates['gate'].eq(0.50)].iloc[0]
    clean = pd.DataFrame([{'Metric': label, 'Without restoration': f'{before[key]:.1%}', 'Adaptive': f'{after[key]:.1%}'} for key,label in [('clean_mAP50','mAP50'),('clean_macro_F1','Macro F1'),('clean_dirty_F1','Dirty-table F1')]])
    st.dataframe(clean,hide_index=True,width='stretch')
    st.caption('Restoration is not guaranteed to improve clean images.')
try:
    summary = json.loads(resource_path(ADAPT+'phase4c_summary.json').read_text(encoding='utf-8'))
    st.metric('Historical combined gain', f"{summary['historical_combined_gain_pp']:+.2f} pp")
    st.caption('Recorded Phase 4c combined statistic; not a change in baseline mAP.')
except (OSError, ValueError, KeyError):
    pass
with st.expander('Original detector reference · Phase 4 historical test'):
    st.caption(f"{data['test_images']} images · {data['test_rois']} annotated regions · previously inspected test set")
    metrics = data['detector_metrics']
    for col, (label, key) in zip(st.columns(4), [('mAP50','mAP50'),('mAP50–95','mAP50_95'),('Macro F1','macro_F1'),('Dirty recall','dirty_recall')]):
        col.metric(label, f'{metrics[key]:.1%}')
    try:
        per_class = pd.read_csv(resource_path(BASE+'final_evaluation/yolo_per_class.csv'))
        st.dataframe(per_class[['class_name','precision','recall','F1']].round(3), hide_index=True, width='stretch')
    except (OSError, ValueError, KeyError):
        pass
st.caption('Validation calibration and historical test results are separate evaluations and should not be compared directly.')
