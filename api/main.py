"""
Production FastAPI Backend for NeuroStruct-AI.

Serves:
- Web Frontend (`web/`) at `/`
- Static generated overlays, PDF reports, and ablation plots
- REST Endpoints:
  - GET  /health
  - POST /analyze-structure
  - GET  /sensor-stream
  - POST /query-code
  - POST /generate-pdf-report
  - GET  /ablation-metrics
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

import yaml
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.pipeline.orchestrator import NeuroStructOrchestrator
from src.ml_dl_prognostics.feature_engineering import extract_vibration_features
from src.reporting.pdf_report_generator import generate_engineering_pdf


with open("config.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

app = FastAPI(
    title="NeuroStruct-AI Enterprise SHM API",
    version=CFG["project"]["version"],
    description="Multimodal Structural Health Monitoring, Predictive Fatigue ML/DL, and ACI RAG Compliance API",
)

cors_env = os.environ.get("CORS_ORIGINS", "").strip()
cors_origins = (
    [origin.strip() for origin in cors_env.split(",") if origin.strip()]
    if cors_env
    else CFG["api"]["cors_origins"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure output directories exist before mounting
for key in ["overlays_dir", "reports_dir", "ablation_dir"]:
    Path(CFG["paths"][key]).mkdir(parents=True, exist_ok=True)

app.mount("/static/overlays", StaticFiles(directory=CFG["paths"]["overlays_dir"]), name="overlays")
app.mount("/static/reports", StaticFiles(directory=CFG["paths"]["reports_dir"]), name="reports")
app.mount("/static/ablation", StaticFiles(directory=CFG["paths"]["ablation_dir"]), name="ablation")
if Path("web").exists():
    app.mount("/web", StaticFiles(directory="web"), name="web")

ORCHESTRATOR = NeuroStructOrchestrator("config.yaml")


class CodeQueryRequest(BaseModel):
    question: str
    context_summary: Optional[str] = None


class PdfRequest(BaseModel):
    structure_name: Optional[str] = "Reinforced Concrete Bridge Pier #B-04"


def _to_url(local_path: str, mount_prefix: str) -> str:
    return f"{mount_prefix}/{Path(local_path).name}"


@app.get("/", response_class=HTMLResponse)
async def serve_frontend() -> HTMLResponse:
    index_file = Path("web/index.html")
    if index_file.exists():
        return HTMLResponse(index_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>NeuroStruct-AI API Running</h1><p>Visit /docs for OpenAPI.</p>")


@app.get("/styles.css", include_in_schema=False)
async def serve_styles_css():
    return FileResponse(Path("web/styles.css"))


@app.get("/app.js", include_in_schema=False)
async def serve_app_js():
    return FileResponse(Path("web/app.js"))


@app.get("/config.js", include_in_schema=False)
async def serve_config_js():
    return FileResponse(Path("web/config.js"))


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "NeuroStruct-AI",
        "version": CFG["project"]["version"],
        "cv_weights_loaded": ORCHESTRATOR.inspector.weights_loaded,
        "ml_models_loaded": ORCHESTRATOR.ml_predictor.loaded,
        "dl_model_loaded": ORCHESTRATOR.dl_detector.loaded,
        "rag_chunks_indexed": len(ORCHESTRATOR.rag_agent.chunks),
    }


@app.post("/analyze-structure")
async def analyze_structure(
    image: Optional[UploadFile] = File(default=None),
    sensor_csv: Optional[UploadFile] = File(default=None),
    demo_preset: Optional[str] = Form(default=None),
    exposure_condition: str = Form(default="humidity_moist_soil"),
    mm_per_pixel: Optional[float] = Form(default=None),
    structure_name: str = Form(default="Concrete Bridge Pier #B-04"),
):
    tmp_dir = Path(CFG["paths"]["processed_data_dir"]) / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    req_id = uuid.uuid4().hex[:8]

    if image is not None:
        img_path = tmp_dir / f"{req_id}_{image.filename}"
        with open(img_path, "wb") as out_f:
            shutil.copyfileobj(image.file, out_f)
    else:
        preset_name = (
            "demo_deck_hairline.png"
            if demo_preset == "hairline"
            else "demo_bridge_pier_severe.png"
        )
        img_path = Path(CFG["paths"]["crack_images_dir"]) / preset_name
        if not img_path.exists():
            raise HTTPException(status_code=404, detail=f"Demo image not found: {img_path}")

    sensor_path: Optional[Path] = None
    if sensor_csv is not None:
        sensor_path = tmp_dir / f"{req_id}_{sensor_csv.filename}"
        with open(sensor_path, "wb") as out_f:
            shutil.copyfileobj(sensor_csv.file, out_f)
    elif demo_preset == "hairline":
        sensor_path = Path(CFG["paths"]["sensor_logs_dir"]) / "demo_sensor_healthy.csv"
    elif demo_preset == "severe":
        sensor_path = Path(CFG["paths"]["sensor_logs_dir"]) / "demo_sensor_critical.csv"

    result = ORCHESTRATOR.run_inspection(
        image_path=img_path,
        sensor_csv_path=sensor_path,
        exposure_condition=exposure_condition,
        mm_per_pixel=mm_per_pixel,
        structure_name=structure_name,
        generate_pdf=False,
    )

    # Convert local overlay paths to web-accessible URLs
    result["overlay_urls"] = {
        "original": _to_url(result["overlays"]["original_path"], "/static/overlays"),
        "segmentation": _to_url(result["overlays"]["segmentation_overlay_path"], "/static/overlays"),
        "gradcam": _to_url(result["overlays"]["gradcam_overlay_path"], "/static/overlays"),
    }
    return result


@app.get("/sensor-stream")
async def sensor_stream(mode: str = "critical"):
    csv_name = "demo_sensor_healthy.csv" if mode == "healthy" else "demo_sensor_critical.csv"
    csv_path = Path(CFG["paths"]["sensor_logs_dir"]) / csv_name
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Sensor log not found. Run data generator first.")

    df = pd.read_csv(csv_path)
    # Add subtle live jitter so repeated polling looks alive
    rng = np.random.default_rng()
    df_live = df.copy()
    df_live["acc_z"] = df_live["acc_z"] + rng.normal(0, 0.015, len(df_live))

    fs = float(CFG["ml_dl_prognostics"]["sampling_rate_hz"])
    feats, fft_payload = extract_vibration_features(df_live, fs=fs)
    dl_out = ORCHESTRATOR.dl_detector.predict(df_live)

    sample = df_live.iloc[::2].head(100)
    return {
        "mode": mode,
        "sampling_rate_hz": fs,
        "timestamps_s": [round(float(v), 4) for v in sample["timestamp_s"]],
        "acc_x": [round(float(v), 4) for v in sample["acc_x"]],
        "acc_y": [round(float(v), 4) for v in sample["acc_y"]],
        "acc_z": [round(float(v), 4) for v in sample["acc_z"]],
        "fft_spectrum": fft_payload,
        "dominant_freq_hz": round(feats["dom_freq_hz"], 2),
        "rms_mag": round(feats["rms_mag"], 4),
        "dl_anomaly": dl_out,
    }


@app.post("/query-code")
async def query_code(req: CodeQueryRequest):
    return ORCHESTRATOR.rag_agent.answer_user_query(
        question=req.question,
        context_summary=req.context_summary,
    )


@app.post("/generate-pdf-report")
async def create_pdf_report(req: PdfRequest):
    if ORCHESTRATOR.last_result is None:
        # Run a quick default inspection so 1-click PDF always works
        demo_img = Path(CFG["paths"]["crack_images_dir"]) / "demo_bridge_pier_severe.png"
        ORCHESTRATOR.run_inspection(
            image_path=demo_img,
            structure_name=req.structure_name or "Concrete Bridge Pier #B-04",
        )

    pdf_path = generate_engineering_pdf(
        ORCHESTRATOR.last_result,
        output_dir=CFG["paths"]["reports_dir"],
        structure_name=req.structure_name or ORCHESTRATOR.last_result["structure_name"],
    )
    return {
        "pdf_filename": Path(pdf_path).name,
        "download_url": _to_url(pdf_path, "/static/reports"),
    }


@app.get("/ablation-metrics")
async def get_ablation_metrics():
    ablation_json = Path(CFG["paths"]["ablation_dir"]) / "ablation_results.json"
    if not ablation_json.exists():
        return {
            "status": "not_run",
            "message": "Run `python experiments/run_ablation_study.py` to generate full ablation benchmarks.",
            "experiments": [],
        }

    with open(ablation_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    plots = []
    for png in sorted(Path(CFG["paths"]["ablation_dir"]).glob("*.png")):
        plots.append(f"/static/ablation/{png.name}")
    data["plot_urls"] = plots
    return data
