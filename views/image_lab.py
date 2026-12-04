from PIL import Image
import streamlit as st

from components.headers import heading, section
from components.media_viewer import image_panel
from core.pipeline import AnalysisPipeline
from core.contracts import Mode
from services.session_service import context
from utils.paths import ROOT

settings, mode = context()
heading("Image processing lab", "Original, decoded preview and processing trace.", mode)
uploaded = st.file_uploader("Upload JPEG or PNG", type=("jpg", "jpeg", "png"), key="lab_image")
if uploaded:
    image = Image.open(uploaded).convert("RGB")
else:
    image = Image.open(ROOT / "data/demo/dining-room.png").convert("RGB")
result = AnalysisPipeline(mode=Mode.DEMO).analyze(image)
columns = st.columns(2)
with columns[0]:
    image_panel("Original", result.original)
with columns[1]:
    image_panel("RGB preview", result.processed)
with st.container(border=True, key="lab_trace"):
    section("Processing trace")
    st.code(f"1. Decode image\n2. Preserve RGB preview\n3. {result.preprocessing_label}\n4. Inference: {result.prediction_state}")
