"""
Classical Machine Learning Prognostics:
- XGBoost Regressor for Remaining Useful Life (RUL in days)
- Random Forest Classifier for Structural Severity (Healthy / Moderate / Critical)
- SHAP TreeExplainer for per-prediction feature attribution
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Any, List

import yaml
import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score

from src.ml_dl_prognostics.feature_engineering import (
    FEATURE_COLUMNS,
    build_feature_table,
)


SEVERITY_NAMES = {
    0: "Healthy",
    1: "Moderate Fatigue",
    2: "Critical Degradation",
}


def train_classical_ml(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    fs = float(cfg["ml_dl_prognostics"]["sampling_rate_hz"])
    csv_path = Path(cfg["paths"]["sensor_logs_dir"]) / "vibration_dataset.csv"

    feat_df = build_feature_table(csv_path, fs=fs)
    X = feat_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_rul = feat_df["rul_days"].to_numpy(dtype=np.float32)
    y_sev = feat_df["severity_label"].to_numpy(dtype=np.int64)

    X_train, X_test, y_rul_tr, y_rul_te, y_sev_tr, y_sev_te = train_test_split(
        X, y_rul, y_sev, test_size=0.22, random_state=seed, stratify=y_sev
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    xgb_model = XGBRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
    )
    xgb_model.fit(X_train_s, y_rul_tr)
    rul_pred = xgb_model.predict(X_test_s)

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        random_state=seed,
    )
    rf_model.fit(X_train_s, y_sev_tr)
    sev_pred = rf_model.predict(X_test_s)

    metrics = {
        "rul_mae_days": round(float(mean_absolute_error(y_rul_te, rul_pred)), 2),
        "rul_r2": round(float(r2_score(y_rul_te, rul_pred)), 4),
        "severity_accuracy": round(float(accuracy_score(y_sev_te, sev_pred)), 4),
        "severity_f1_macro": round(float(f1_score(y_sev_te, sev_pred, average="macro")), 4),
    }

    for p_key in ["xgboost_path", "rf_classifier_path", "scaler_path"]:
        Path(cfg["ml_dl_prognostics"][p_key]).parent.mkdir(parents=True, exist_ok=True)

    with open(cfg["ml_dl_prognostics"]["xgboost_path"], "wb") as f:
        pickle.dump(xgb_model, f)
    with open(cfg["ml_dl_prognostics"]["rf_classifier_path"], "wb") as f:
        pickle.dump(rf_model, f)
    with open(cfg["ml_dl_prognostics"]["scaler_path"], "wb") as f:
        pickle.dump(scaler, f)

    metrics_path = Path(cfg["paths"]["processed_data_dir"]) / "classical_ml_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[ML-Train] Classical ML trained -> {metrics}")
    return metrics


class ClassicalPrognosticsPredictor:
    """Inference + SHAP explainability wrapper for RUL & Severity."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        ml_cfg = cfg["ml_dl_prognostics"]
        self.loaded = False

        xgb_p = Path(ml_cfg["xgboost_path"])
        rf_p = Path(ml_cfg["rf_classifier_path"])
        sc_p = Path(ml_cfg["scaler_path"])

        if xgb_p.exists() and rf_p.exists() and sc_p.exists():
            with open(xgb_p, "rb") as f:
                self.xgb = pickle.load(f)
            with open(rf_p, "rb") as f:
                self.rf = pickle.load(f)
            with open(sc_p, "rb") as f:
                self.scaler = pickle.load(f)
            self.explainer = shap.TreeExplainer(self.xgb)
            self.loaded = True
        else:
            self.xgb = None
            self.rf = None
            self.scaler = None
            self.explainer = None

    def predict(self, feature_dict: Dict[str, float]) -> Dict[str, Any]:
        x_vec = np.array([[feature_dict.get(col, 0.0) for col in FEATURE_COLUMNS]], dtype=np.float32)

        if not self.loaded:
            # Heuristic fallback if models are not yet trained
            crack_w = feature_dict.get("max_crack_width_mm", 0.0)
            dom_f = feature_dict.get("dom_freq_hz", 22.0)
            rul = float(np.clip(2200.0 - crack_w * 1650.0 - max(0.0, 22.0 - dom_f) * 60.0, 15.0, 2500.0))
            sev_id = 2 if (crack_w > 0.40 or rul < 250) else (1 if crack_w > 0.16 else 0)
            return {
                "predicted_rul_days": round(rul, 1),
                "severity_class_id": sev_id,
                "severity_label": SEVERITY_NAMES[sev_id],
                "severity_probabilities": {
                    "Healthy": 0.85 if sev_id == 0 else 0.08,
                    "Moderate Fatigue": 0.78 if sev_id == 1 else 0.12,
                    "Critical Degradation": 0.88 if sev_id == 2 else 0.05,
                },
                "shap_top_drivers": [
                    {"feature": "max_crack_width_mm", "impact_days": round(-crack_w * 500, 1)},
                    {"feature": "dom_freq_hz", "impact_days": round((dom_f - 18.0) * 25, 1)},
                ],
                "models_loaded": False,
            }

        x_scaled = self.scaler.transform(x_vec)
        rul_days = float(np.clip(self.xgb.predict(x_scaled)[0], 5.0, 3650.0))
        sev_id = int(self.rf.predict(x_scaled)[0])
        probs = self.rf.predict_proba(x_scaled)[0]

        shap_vals = self.explainer.shap_values(x_scaled)[0]
        top_idx = np.argsort(np.abs(shap_vals))[::-1][:5]
        shap_drivers: List[Dict[str, Any]] = [
            {
                "feature": FEATURE_COLUMNS[i],
                "value": round(float(x_vec[0, i]), 4),
                "impact_days": round(float(shap_vals[i]), 2),
            }
            for i in top_idx
        ]

        prob_map = {
            SEVERITY_NAMES[i]: round(float(probs[i]), 4)
            for i in range(len(probs))
        }

        return {
            "predicted_rul_days": round(rul_days, 1),
            "severity_class_id": sev_id,
            "severity_label": SEVERITY_NAMES.get(sev_id, "Unknown"),
            "severity_probabilities": prob_map,
            "shap_top_drivers": shap_drivers,
            "models_loaded": True,
        }


if __name__ == "__main__":
    train_classical_ml()
