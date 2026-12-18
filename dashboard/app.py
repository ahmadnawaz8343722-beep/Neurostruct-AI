"""
Secondary Streamlit Research Dashboard for Rapid Academic Ablation Inspection.
Run with: `streamlit run dashboard/app.py`
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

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
        img_dir = Path(CFG["paths"]["crack_images_dir"])
        sample_imgs = sorted([p.name for p in img_dir.glob("*.png")])
        selected_img = st.selectbox("Select Concrete Sample", sample_imgs)
        exposure = st.selectbox(
            "ACI 224R-01 Exposure Condition",
            ["dry_air", "humidity_moist_soil", "deicing_chemicals", "seawater_spray", "water_retaining"],
            index=1,
        )
        run_btn = st.button("Run Neuro-Symbolic Pipeline", type="primary", use_container_width=True)

    with col_res:
        if run_btn and selected_img:
            orch = get_orchestrator()
            res = orch.run_inspection(
                image_path=img_dir / selected_img,
                exposure_condition=exposure,
                structure_name=selected_img,
            )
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
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("ACI Compliance & Cited Remediation")
            st.info(res["aci_compliance"]["compliance_status"])
            for rec in res["aci_compliance"]["remediation_plan"]:
                st.write(f"- {rec}")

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
    q = st.text_input("Ask ACI 224R-01 / ACI 562 Copilot", "What is the tolerable crack width for seawater spray?")
    if st.button("Retrieve Grounded Clauses"):
        orch = get_orchestrator()
        ans = orch.rag_agent.answer_user_query(q)
        st.markdown(ans["answer"])
