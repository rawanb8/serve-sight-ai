import streamlit as st

from components.headers import heading
from services.session_service import context

settings, mode = context()
heading("Live table detection", "Real checkpoint inference and explicit integration status.", mode)
st.page_link("views/image_analysis.py", label="Open live image analysis workflow", icon=":material/videocam:")
