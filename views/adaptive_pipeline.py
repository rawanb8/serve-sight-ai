from time import perf_counter
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from components.headers import heading
from components.image_selector import select_image
from core.adaptive import quality_features
from core.preprocessing import image_quality_metrics
from services.session_service import context, _adaptive_preprocessor

ACTIONS = {'none':'No restoration','median_3':'Median filtering (3 × 3)','gamma_065':'Gamma correction (0.65)'}

def degrade(rgb, condition, strength):
    if condition=='Original':
        return rgb.copy()
    if condition=='Low illumination':
        return np.clip(rgb.astype(np.float32)*strength,0,255).astype(np.uint8)
    rng = np.random.default_rng(42)
    if condition=='Gaussian noise':
        return np.clip(rgb.astype(np.float32)+rng.normal(0,strength,rgb.shape),0,255).astype(np.uint8)
    if condition=='Impulse noise':
        out=rgb.copy(); mask=rng.random(rgb.shape[:2]); out[mask<strength/2]=0; out[mask>1-strength/2]=255; return out
    if condition=='Gaussian blur':
        return cv2.GaussianBlur(rgb,(int(strength),int(strength)),0)
    raise ValueError('Unknown condition')

settings,mode=context()
heading('Adaptive Pipeline','Automatic restoration based on image quality.',mode)
controls,workspace=st.columns([1,2.4],gap='medium')
with controls:
    with st.container(border=True):
        st.markdown('#### Input image')
        row,image,_,_=select_image('adaptive_lab')
        uid=str(row['image_uid']); original=np.asarray(image,dtype=np.uint8)
    with st.container(border=True):
        st.markdown('#### Image condition')
        condition=st.selectbox('Condition',['Original','Low illumination','Gaussian noise','Impulse noise','Gaussian blur'])
        strength=0
        if condition=='Low illumination':
            strength=st.slider('Brightness factor',0.2,1.0,0.6,0.1)
        elif condition=='Gaussian noise':
            strength=st.slider('Noise standard deviation',5,40,15)
        elif condition=='Impulse noise':
            strength=st.slider('Noise proportion',0.01,0.10,0.03,0.01)
        elif condition=='Gaussian blur':
            strength=st.selectbox('Blur kernel',[3,5,7,9])
        if condition!='Original':
            st.caption('Synthetic degradation for demonstration.')
        run=st.button('Run adaptive pipeline',type='primary',width='stretch')
input_rgb=degrade(original,condition,strength)
fingerprint=(uid,condition,strength)
if run:
    try:
        with st.spinner('Assessing image quality…'):
            processor=_adaptive_preprocessor()
            started=perf_counter()
            prepared=processor.prepare(Image.fromarray(input_rgb))
            elapsed=(perf_counter()-started)*1000
            features=quality_features(cv2.cvtColor(input_rgb,cv2.COLOR_RGB2BGR))
            vector=pd.DataFrame([[features[name] for name in processor.feature_columns]],columns=processor.feature_columns)
            scores=processor.router.predict_proba(vector)[0]
            index=int(np.argmax(scores)); proposed=str(processor.router.classes_[index]); score=float(scores[index])
            action=prepared.label.split('action=',1)[1].split(' ·',1)[0]
            st.session_state['adaptive_result_v4']={'key':fingerprint,'output':np.asarray(prepared.inference,dtype=np.uint8),'features':features,'scores':pd.DataFrame({'Action':[ACTIONS.get(str(x),str(x)) for x in processor.router.classes_],'Score':scores}),'proposed':proposed,'score':score,'action':action,'gate':processor.gate,'elapsed':elapsed}
    except Exception as error:
        st.error(f'Adaptive routing failed: {error}')
result=st.session_state.get('adaptive_result_v4')
if result and result['key']!=fingerprint:
    result=None
restored=result['output'] if result else input_rgb
with workspace:
    with st.container(border=True):
        a,b=st.columns(2)
        a.image(input_rgb,caption='Router input',width='stretch')
        b.image(restored,caption='Restored output' if result else 'Not processed yet',width='stretch')
        if result:
            st.markdown(f"**Selected operation:** {ACTIONS.get(result['action'],result['action'])}")
            a,b,c=st.columns(3)
            a.metric('Router score',f"{result['score']:.3f}")
            b.metric('Decision gate',f"{result['gate']:.2f}")
            c.metric('Processing time',f"{result['elapsed']:.1f} ms")
            if result['score']<result['gate']:
                st.caption('Score below gate: preserve the input image.')
            st.caption('Router scores are uncalibrated; synthetic tests do not establish real-camera performance.')
    if result:
        stages,quality,features_tab=st.tabs(['Processing stages','Quality measurements','Router features'])
        with stages:
            a,b,c=st.columns(3)
            a.image(original,caption='1. Source',width='stretch')
            b.image(input_rgb,caption='2. Router input',width='stretch')
            c.image(restored,caption='3. Restored',width='stretch')
            st.bar_chart(result['scores'].set_index('Action')['Score'],horizontal=True,color='#326449',height=180)
        with quality:
            before=image_quality_metrics(input_rgb); after=image_quality_metrics(restored)
            rows=[]
            for key,value in before.items():
                scale=100 if key in ('edge_density','clipping') else 1
                name=key.replace('_',' ').title()+(' (%)' if scale==100 else '')
                rows.append({'Measurement':name,'Before':value*scale,'After':after[key]*scale,'Change':(after[key]-value)*scale})
            table=pd.DataFrame(rows)
            st.dataframe(table.round(4),hide_index=True,width='stretch')
            st.download_button('Export measurements',table.to_csv(index=False),file_name='adaptive_measurements.csv',mime='text/csv')
        with features_tab:
            st.dataframe(pd.DataFrame([{'Feature':k,'Value':v} for k,v in result['features'].items()]).round(5),hide_index=True,width='stretch')
