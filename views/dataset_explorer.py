from collections import Counter
from io import BytesIO
import streamlit as st
from PIL import Image
from components.headers import heading
from components.image_selector import approved_data, friendly_label, SPLITS
from services.dataset_service import annotate_ground_truth, image_and_label_paths, load_rgb_image, read_yolo_annotations
from services.session_service import context

@st.cache_data(show_spinner=False, max_entries=120)
def thumbnail(path, modified):
    with Image.open(path) as source:
        image = source.convert('RGB')
        image.thumbnail((280, 185))
        canvas = Image.new('RGB', (280,185), '#EAE5DA')
        canvas.paste(image, ((280-image.width)//2, (185-image.height)//2))
        buffer = BytesIO()
        canvas.save(buffer, format='JPEG', quality=85)
        return buffer.getvalue()


def choose(uid):
    st.session_state['selected_dataset_image'] = uid


def step_page(direction):
    st.session_state['gallery_page'] += direction

settings, mode = context()
heading('Dataset Explorer', 'Browse restaurant images and inspect their annotations.', mode)
root, data = approved_data()
with st.container(border=True):
    a,b,c = st.columns([2,1.5,1])
    dataset = a.selectbox('Dataset', ['All datasets', *sorted(data['dataset'].unique())], format_func=lambda x:x.replace('_',' ').title(), key='gallery_dataset')
    split = b.selectbox('Split', ['All splits','train','valid','test'], format_func=lambda x:SPLITS.get(x,x), key='gallery_split')
    size = c.selectbox('Images per page', [3,6,9,12], index=1)
filtered = data
if dataset != 'All datasets':
    filtered = filtered[filtered['dataset'].eq(dataset)]
if split != 'All splits':
    filtered = filtered[filtered['assigned_split'].eq(split)]
if filtered.empty:
    st.info('No images match these filters.')
    st.stop()
current = st.session_state.get('selected_dataset_image')
uids = filtered['image_uid'].astype(str).tolist()
if current not in uids:
    current = uids[0]
    choose(current)
signature = (dataset,split,size)
if st.session_state.get('gallery_filter_signature') != signature:
    st.session_state['gallery_page'] = uids.index(current)//size + 1
    st.session_state['gallery_filter_signature'] = signature
pages = max(1,(len(filtered)+size-1)//size)
page = min(pages,max(1,st.session_state.get('gallery_page',1)))
st.session_state['gallery_page'] = page
nav1, nav2, nav3 = st.columns([1,2,1])
nav1.button('Previous', disabled=page==1,on_click=step_page,args=(-1,),width='stretch')
nav2.caption(f'Page {page} of {pages} · {len(filtered):,} available images')
nav3.button('Next', disabled=page==pages,on_click=step_page,args=(1,),width='stretch')
columns = st.columns(3)
for i, (_, row) in enumerate(filtered.iloc[(page-1)*size:page*size].iterrows()):
    uid = str(row['image_uid'])
    with columns[i%3]:
        with st.container(border=True):
            try:
                path, _ = image_and_label_paths(root,row)
                st.image(thumbnail(str(path),path.stat().st_mtime_ns),width='stretch')
            except (OSError,ValueError):
                st.caption('Image unavailable')
                continue
            st.markdown(f"**{friendly_label(row)}**")
            st.button('Selected' if uid==current else 'Inspect',key=f'gallery_select_{uid}', type='primary' if uid==current else 'secondary', disabled=uid==current, on_click=choose,args=(uid,),width='stretch')
row = filtered.loc[filtered['image_uid'].astype(str).eq(current)].iloc[0]
try:
    path,label_path = image_and_label_paths(root,row)
    image = load_rgb_image(path)
    annotations = read_yolo_annotations(label_path,image.size)
except (OSError,ValueError) as error:
    st.error(f'Could not inspect image: {error}')
    st.stop()
st.divider()
st.markdown(f'### {friendly_label(row)}')
visual, details = st.columns([2,1])
with visual:
    view = st.radio('Image view',['Original','Ground truth','Side-by-side'],horizontal=True)
    if view=='Side-by-side':
        a,b=st.columns(2)
        a.image(image,caption='Original',width='stretch')
        b.image(annotate_ground_truth(image,annotations),caption='Ground truth',width='stretch')
    else:
        st.image(image if view=='Original' else annotate_ground_truth(image,annotations),width='stretch')
with details:
    st.caption(f'{image.width} × {image.height} px · RGB uint8')
    st.caption(row['dataset'].replace('_',' ').title())
    st.metric('Annotated tables',len(annotations))
    counts=Counter(item['class_name'] for item in annotations)
    for status in ('occupied','unoccupied-clean','unoccupied-dirty'):
        style=settings.statuses[status]
        st.html(f'<div style="display:flex;justify-content:space-between;background:{style["background"]};padding:8px 12px;border-left:3px solid {style["color"]};border-radius:6px;margin-bottom:5px;color:#222920"><span>{style["label"]}</span><strong>{counts.get(status,0)}</strong></div>')
    st.caption('Dataset annotations, not model predictions.')
a,b,c=st.columns(3)
if a.button('Image processing',type='primary',width='stretch'):
    st.switch_page('views/image_lab.py')
if b.button('Adaptive pipeline',width='stretch'):
    st.switch_page('views/adaptive_pipeline.py')
if c.button('Detect tables',width='stretch'):
    st.switch_page('views/live_detection.py')
with st.expander('Annotation coordinates'):
    st.dataframe([{'Table':i,'Class':a['class_name'],'X1':a['box'][0],'Y1':a['box'][1],'X2':a['box'][2],'Y2':a['box'][3]} for i,a in enumerate(annotations,1)],hide_index=True,width='stretch')
