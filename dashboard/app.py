"""
Secondary Streamlit Research Dashboard for Rapid Academic Ablation Inspection.
Run with: `streamlit run dashboard/app.py`
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from src.pipeline.orchestrator import NeuroStructOrchestrator


st.set_page_config(
    page_title="NeuroStruct-AI | Research & Ablation Dashboard",
    page_icon="🏗️",
    layout="wide",
)

with open("config.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


@st.cache_resource
def get_orchestrator() -> NeuroStructOrchestrator:
    return NeuroStructOrchestrator("config.yaml")


def build_pdf_report(res: dict, structure_name: str, exposure: str) -> bytes:
    """Generate a PDF report from inspection results using reportlab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("NeuroStruct-AI: Structural Inspection Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"<b>Sample / Structure:</b> {structure_name}", styles["Normal"]))
    story.append(Paragraph(f"<b>ACI 224R-01 Exposure:</b> {exposure}", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Key Diagnostic Metrics", styles["Heading2"]))
    story.append(Paragraph(f"• Health Score: {res['structural_health_score']} / 100", styles["Normal"]))
    story.append(Paragraph(f"• Max Crack Width: {res['cv_metrology']['max_crack_width_mm']:.3f} mm", styles["Normal"]))
    story.append(Paragraph(f"• Predicted RUL: {res['ml_prognostics']['predicted_rul_days']:.0f} days", styles["Normal"]))
    story.append(Paragraph(f"• Stiffness Loss: {res['dl_anomaly']['estimated_stiffness_loss_pct']:.1f}%", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("ACI Compliance & Cited Remediation", styles["Heading2"]))
    story.append(Paragraph(f"<b>Status:</b> {res['aci_compliance']['compliance_status']}", styles["Normal"]))
    story.append(Spacer(1, 6))
    for rec in res["aci_compliance"]["remediation_plan"]:
        story.append(Paragraph(f"- {rec}", styles["Normal"]))
        story.append(Spacer(1, 4))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


st.title("🏗️ NeuroStruct-AI: Academic Research & Ablation Workbench")
st.caption("Multimodal CV/CNN Crack Metrology + Predictive Fatigue ML/DL + Hybrid ACI RAG")

tab_inspect, tab_ablation, tab_rag = st.tabs([
    "🔬 Multimodal Specimen Inspector",
    "📊 Ablation Study Benchmarks",
    "📚 ACI Code RAG Explorer",
])

with tab_inspect:
    col_cfg, col_res = st.columns([1, 2.2])
    with col_cfg:
        input_mode = st.radio(
            "Image Input Source",
            ["Demo Sample", "Upload Photo", "Take Photo (Camera)"],
            horizontal=False,
        )

        img_dir = Path(CFG["paths"]["crack_images_dir"])
        selected_img_path = None
        structure_name = None

        if input_mode == "Demo Sample":
            sample_imgs = sorted([p.name for p in img_dir.glob("*.png")])
            selected_img = st.selectbox("Select Concrete Sample", sample_imgs)
            if selected_img:
                selected_img_path = img_dir / selected_img
                structure_name = selected_img

        elif input_mode == "Upload Photo":
            uploaded_file = st.file_uploader(
                "Upload Crack Image",
                type=["png", "jpg", "jpeg"],
            )
            if uploaded_file is not None:
                suffix = Path(uploaded_file.name).suffix or ".png"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    selected_img_path = Path(tmp.name)
                structure_name = uploaded_file.name

        else:
            camera_photo = st.camera_input("Take a Photo of the Crack")
            if camera_photo is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    tmp.write(camera_photo.getvalue())
                    selected_img_path = Path(tmp.name)
                structure_name = "camera_capture.png"

        exposure = st.selectbox(
            "ACI 224R-01 Exposure Condition",
            ["dry_air", "humidity_moist_soil", "deicing_chemicals", "seawater_spray", "water_retaining"],
            index=1,
        )
        run_btn = st.button("Run Neuro-Symbolic Pipeline", type="primary", use_container_width=True)

        if run_btn:
            if selected_img_path is not None:
                orch = get_orchestrator()
                res = orch.run_inspection(
                    image_path=selected_img_path,
                    exposure_condition=exposure,
                    structure_name=structure_name,
                )
                st.session_state["last_res"] = res
                st.session_state["last_structure_name"] = structure_name
                st.session_state["last_exposure"] = exposure
            else:
                st.warning("Pehle koi image select, upload ya camera se capture karo.")

    with col_res:
        if "last_res" in st.session_state:
            res = st.session_state["last_res"]
            s_name = st.session_state["last_structure_name"]
            exp_cond = st.session_state["last_exposure"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Health Score", f"{res['structural_health_score']} / 100")
            m2.metric("Max Crack Width", f"{res['cv_metrology']['max_crack_width_mm']:.3f} mm")
            m3.metric("Predicted RUL", f"{res['ml_prognostics']['predicted_rul_days']:.0f} days")
            m4.metric("Stiffness Loss", f"{res['dl_anomaly']['estimated_stiffness_loss_pct']:.1f}%")

            c1, c2, c3 = st.columns(3)
            c1.image(res["overlays"]["original_path"], caption="Original Surface", use_container_width=True)
            c2.image(res["overlays"]["segmentation_overlay_path"], caption="Attention U-Net Neon Mask", use_container_width=True)
            c3.image(res["overlays"]["gradcam_overlay_path"], caption="Grad-CAM Saliency", use_container_width=True)

            fft = res["fft_spectrum"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fft["frequencies_hz"], y=fft["magnitudes"], fill="tozeroy", name="FFT"))
            fig.update_layout(title="Vibration Modal Frequency Spectrum (FFT)", xaxis_title="Hz", yaxis_title="Magnitude (g)", height=280)
