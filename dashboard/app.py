"""
NeuroStruct-AI: Academic Research & Ablation Workbench
Run with: `streamlit run dashboard/app.py`
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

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


def safe_text(val: object) -> str:
    return escape(str(val))


def build_pdf_report(res: dict, structure_name: str, exposure: str) -> bytes:
    """Generate a clean, professional PDF report with metrics, images & ACI plan."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "CustomH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    normal = styles["Normal"]

    story = [
        Paragraph("NeuroStruct-AI: Structural Inspection Report", title_style),
        Paragraph(
            f"<b>Sample / Structure:</b> {safe_text(structure_name)} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>ACI 224R-01 Exposure:</b> {safe_text(exposure)}",
            normal,
        ),
        Spacer(1, 14),
    ]

    # Metrics Table
    story.append(Paragraph("1. Key Diagnostic Metrics", h2_style))
    score = res["structural_health_score"]
    width_mm = f"{res['cv_metrology']['max_crack_width_mm']:.3f} mm"
    rul_days = f"{res['ml_prognostics']['predicted_rul_days']:.0f} days"
    stiff_loss = f"{res['dl_anomaly']['estimated_stiffness_loss_pct']:.1f}%"

    data = [
        ["Metric", "Value"],
        ["Structural Health Score", f"{score} / 100"],
        ["Max Crack Width", width_mm],
        ["Predicted RUL", rul_days],
        ["Estimated Stiffness Loss", stiff_loss],
    ]
    tbl = Table(data, colWidths=[260, 260])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 12))

    # Visual Overlays (if files exist)
    story.append(Paragraph("2. Computer Vision & Grad-CAM Overlays", h2_style))
    img_row = []
    cap_row = []
    overlays = res.get("overlays", {})
    for key, caption in [
        ("original_path", "Original Surface"),
        ("segmentation_overlay_path", "U-Net Mask"),
        ("gradcam_overlay_path", "Grad-CAM Saliency"),
    ]:
        p = overlays.get(key)
        if p and Path(p).exists():
            try:
                img_row.append(RLImage(str(p), width=165, height=120))
                cap_row.append(Paragraph(f"<b>{caption}</b>", normal))
            except Exception:
                pass

    if img_row:
        img_tbl = Table([img_row, cap_row], colWidths=[175] * len(img_row))
        img_tbl.setStyle(
            TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])
        )
        story.append(img_tbl)
        story.append(Spacer(1, 12))

    # ACI Compliance
    story.append(Paragraph("3. ACI Compliance & Cited Remediation", h2_style))
    status = safe_text(res["aci_compliance"]["compliance_status"])
    story.append(Paragraph(f"<b>Status:</b> {status}", normal))
    story.append(Spacer(1, 6))
    for rec in res["aci_compliance"]["remediation_plan"]:
        story.append(Paragraph(f"&bull; {safe_text(rec)}", normal))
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
            [
                "dry_air",
                "humidity_moist_soil",
                "deicing_chemicals",
                "seawater_spray",
                "water_retaining",
            ],
            index=1,
        )
        run_btn = st.button(
            "Run Neuro-Symbolic Pipeline",
            type="primary",
            use_container_width=True,
        )

        if run_btn:
            if selected_img_path is not None:
                with st.spinner("Running analysis..."):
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
            c1.image(
                res["overlays"]["original_path"],
                caption="Original Surface",
                use_container_width=True,
            )
            c2.image(
                res["overlays"]["segmentation_overlay_path"],
                caption="Attention U-Net Neon Mask",
                use_container_width=True,
            )
            c3.image(
                res["overlays"]["gradcam_overlay_path"],
                caption="Grad-CAM Saliency",
                use_container_width=True,
            )

            fft = res["fft_spectrum"]
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=fft["frequencies_hz"],
                    y=fft["magnitudes"],
                    fill="tozeroy",
                    name="FFT",
                )
            )
            fig.update_layout(
                title="Vibration Modal Frequency Spectrum (FFT)",
                xaxis_title="Hz",
                yaxis_title="Magnitude (g)",
                height=280,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("ACI Compliance & Cited Remediation")
            st.info(res["aci_compliance"]["compliance_status"])
            for rec in res["aci_compliance"]["remediation_plan"]:
                st.write(f"- {rec}")

            try:
                pdf_bytes = build_pdf_report(res, s_name, exp_cond)
                st.download_button(
                    label="📄 Download Full PDF Report",
                    data=pdf_bytes,
                    file_name=f"NeuroStruct_Report_{Path(s_name).stem}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"PDF banate waqt error aaya: {e}")

with tab_ablation:
    ab_path = Path(CFG["paths"]["ablation_dir"]) / "ablation_results.json"
    if ab_path.exists():
        data = json.loads(ab_path.read_text(encoding="utf-8"))
        df_ab = pd.DataFrame(data["experiments"])
        st.dataframe(df_ab, use_container_width=True)
        fig_ab = px.bar(
            df_ab,
            x="configuration",
            y="overall_f1",
            color="configuration",
            title="Ablation Comparison: Overall Diagnostic F1 Score",
        )
        st.plotly_chart(fig_ab, use_container_width=True)
    else:
        st.warning("Run `python experiments/run_ablation_study.py` to populate ablation metrics.")

with tab_rag:
    q = st.text_input(
        "Ask ACI 224R-01 / ACI 562 Copilot",
        "What is the tolerable crack width for seawater spray?",
    )
    if st.button("Retrieve Grounded Clauses"):
        orch = get_orchestrator()
        ans = orch.rag_agent.answer_user_query(q)
        st.markdown(ans["answer"])
