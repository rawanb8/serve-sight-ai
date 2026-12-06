import streamlit as st
from components.headers import heading
from services.session_service import context

settings, mode = context()
heading('Research & Conclusions', 'Project findings and next steps', mode)
st.markdown('### Findings')
st.write('Image quality affects table recognition. The recorded experiments show that selective median filtering and gamma correction can recover detection performance under certain synthetic degradations. The adaptive router selects a restoration operation without changing the trained YOLO detector.')
st.markdown('### Limitations')
st.markdown('''- Restaurants arrange their clean tables differently. Some leave them empty, while others prepare them with clean plates, napkins and cutlery. These differences can cause the detector to confuse clean and dirty tables.
- Lighting, camera angles, occlusion and small or distant tables can make recognition more difficult.
- The historical test set was previously inspected, and synthetic degradation does not fully represent actual restaurant camera conditions.''')
st.markdown('### Future work')
st.markdown('''- Expand the annotated dataset to include more restaurant layouts, table settings and camera conditions.
- Improve clean-versus-dirty recognition and validate the adaptive system on independent restaurant footage.''')
