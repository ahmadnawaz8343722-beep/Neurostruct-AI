"""
End-to-End Multimodal Inference Orchestrator:
CV/CNN (Attention U-Net + Grad-CAM + Metrology)
  -> ML/DL Prognostics (FFT + XGBoost/RF + SHAP + 1D-CNN/Bi-LSTM)
  -> NLP/RAG (FAISS + BM25 + ACI Clause Compliance)
  -> PDF Report Synthesizer
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Any, Optional

import yaml
import pandas as pd

from src.cv_cnn.crack_metrology import CrackInspector
from src.ml_dl_prognostics.feature_engineering import extract_vibration_features
from src.ml_dl_prognostics.classical_ml import ClassicalPrognosticsPredictor
from src.ml_dl_prognostics.sequence_dl import SequenceAnomalyDetector
from src.nlp_rag.retriever_agent import HybridACIRetriever
from src.reporting.pdf_report_generator import generate_engineering_pdf


class NeuroStructOrchestrator:
    """Unified neuro-symbolic inference pipeline with stage latency & confidence tracking."""

    def __init__(self, config_path: str = "config.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.inspector = CrackInspector(self.cfg)
        self.ml_predictor = ClassicalPrognosticsPredictor(self.cfg)
        self.dl_detector = SequenceAnomalyDetector(self.cfg)
        self.rag_agent = HybridACIRetriever(self.cfg)
        self.last_result: Optional[Dict[str, Any]] = None

    def run_inspection(
        self,
        image_path: str | Path,
        sensor_csv_path: Optional[str | Path] = None,
        exposure_condition: str = "humidity_moist_soil",
        mm_per_pixel: Optional[float] = None,
        structure_name: str = "Concrete Structural Element",
        generate_pdf: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # Stage 1: CV/CNN + Metrology
        t_cv0 = time.perf_counter()
        cv_out = self.inspector.inspect_image(
            image_path=image_path,
            mm_per_pixel=mm_per_pixel,
            output_dir=Path(self.cfg["paths"]["overlays_dir"]),
        )
        t_cv_ms = (time.perf_counter() - t_cv0) * 1000.0

        # Stage 2: Vibration Feature Extraction + ML/DL Prognostics
        t_ml0 = time.perf_counter()
        if sensor_csv_path is None:
            # Choose matching demo sensor profile based on crack severity
            max_w = cv_out["metrology"]["max_crack_width_mm"]
            default_csv = (
                "demo_sensor_critical.csv" if max_w >= 0.30 else "demo_sensor_healthy.csv"
            )
            sensor_csv_path = Path(self.cfg["paths"]["sensor_logs_dir"]) / default_csv

        df_sensor = pd.read_csv(sensor_csv_path)
        fs = float(self.cfg["ml_dl_prognostics"]["sampling_rate_hz"])
        feats, fft_payload = extract_vibration_features(
            df_sensor, fs=fs, crack_features=cv_out["metrology"]
        )
        ml_out = self.ml_predictor.predict(feats)
        dl_out = self.dl_detector.predict(df_sensor)
        t_ml_ms = (time.perf_counter() - t_ml0) * 1000.0

        # Stage 3: Neuro-Symbolic ACI RAG Compliance
        t_rag0 = time.perf_counter()
        rag_out = self.rag_agent.evaluate_compliance(
            metrology=cv_out["metrology"],
            prognostics=ml_out,
            dl_anomaly=dl_out,
            exposure_condition=exposure_condition,
        )
        t_rag_ms = (time.perf_counter() - t_rag0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0

        # Structural Health Index (0 - 100)
        crack_penalty = min(45.0, cv_out["metrology"]["max_crack_width_mm"] * 55.0)
        stiff_penalty = min(35.0, dl_out["estimated_stiffness_loss_pct"] * 0.9)
        rul_bonus = min(20.0, (ml_out["predicted_rul_days"] / 2000.0) * 20.0)
        health_score = round(float(max(5.0, min(99.0, 80.0 - crack_penalty - stiff_penalty + rul_bonus))), 1)

        result: Dict[str, Any] = {
            "structure_name": structure_name,
            "structural_health_score": health_score,
            "cv_metrology": cv_out["metrology"],
            "overlays": cv_out["overlays"],
            "ml_prognostics": ml_out,
            "dl_anomaly": dl_out,
            "fft_spectrum": fft_payload,
            "vibration_summary": {
                "dominant_freq_hz": round(feats["dom_freq_hz"], 2),
                "rms_resultant_g": round(feats["rms_mag"], 4),
                "kurtosis_z": round(feats["kurtosis_z"], 3),
                "spectral_entropy": round(feats["spectral_entropy"], 3),
            },
            "aci_compliance": rag_out,
            "latency_ms": {
                "cv_cnn": round(t_cv_ms, 2),
                "ml_dl": round(t_ml_ms, 2),
                "nlp_rag": round(t_rag_ms, 2),
                "total": round(total_ms, 2),
            },
        }

        if generate_pdf:
            pdf_path = generate_engineering_pdf(
                result,
                output_dir=self.cfg["paths"]["reports_dir"],
                structure_name=structure_name,
            )
            result["pdf_report_path"] = pdf_path

        self.last_result = result
        return result
