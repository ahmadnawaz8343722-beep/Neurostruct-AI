---
title: NeuroStruct-AI
emoji: 🏗️
colorFrom: cyan
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# NeuroStruct-AI: Enterprise Structural Health Monitoring & ACI Compliance Platform

**NeuroStruct-AI** is an end-to-end multimodal neuro-symbolic Structural Health Monitoring (SHM) platform combining **Computer Vision (Attention U-Net + Grad-CAM + Euclidean Distance Transform)**, **Predictive Fatigue ML/DL (FFT + XGBoost/SHAP + 1D-CNN-BiLSTM)**, **Hybrid Retrieval-Augmented Generation (FAISS + BM25 over ACI 224R-01 & ACI 562)**, **Automated Engineering PDF Reporting (ReportLab)**, and a **Dark-Mode ConTech SaaS Web Platform (FastAPI + Tailwind CSS + Chart.js)**.

---

## Architecture

```text
Concrete Image ──► Attention U-Net + Grad-CAM ──► Skeletonization & EDT (mm/px) ──┐
                                                                                   ├──► Multimodal Feature Fusion
3-Axis Accel CSV ──► FFT + Time-Domain Features + 1D-CNN-BiLSTM ──────────────────┘         │
                                                                                             ▼
ACI 224R-01 / 562 ──► FAISS + BM25 Hybrid Index ◄── Neuro-Symbolic Query ◄── XGBoost RUL + SHAP
                                │
                                ▼
                  Cited Remediation + ReportLab PDF + FastAPI / Web Studio
```

---

## Quickstart (Out-of-the-Box)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate synthetic multimodal datasets (crack images/masks, 3-axis accelerometer logs, ACI corpus):**
   ```bash
   python data/generate_synthetic_data.py
   ```

3. **Train CV/CNN, Classical ML, Sequence DL & Index ACI Codes:**
   ```bash
   python -m src.cv_cnn.train_segmentation
   python -m src.ml_dl_prognostics.classical_ml
   python -m src.ml_dl_prognostics.sequence_dl
   python -m src.nlp_rag.ingest_codes
   ```

4. **Run Reproducible Ablation Study (generates 300-DPI dark/light plots & tables):**
   ```bash
   python -m experiments.run_ablation_study
   ```

5. **Launch Enterprise Web Platform & FastAPI Backend:**
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Open `http://localhost:8000` in your browser (OpenAPI docs at `http://localhost:8000/docs`).

6. **Launch Secondary Streamlit Research Dashboard (optional):**
   ```bash
   streamlit run dashboard/app.py
   ```
