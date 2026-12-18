"""
Sequence Deep Learning (PyTorch 1D-CNN + Bi-LSTM) on Sliding-Window
3-Axis Accelerometer Time-Series for Stiffness Degradation & Anomaly Detection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score


class CNNBiLSTM(nn.Module):
    """1D-CNN local motif extractor + Bidirectional LSTM temporal encoder."""

    def __init__(self, in_channels: int = 3, hidden_dim: int = 48) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 3) -> (B, 3, T)
        x = x.permute(0, 2, 1)
        feat = self.conv(x)  # (B, 64, T/4)
        feat = feat.permute(0, 2, 1)  # (B, T/4, 64)
        out, _ = self.lstm(feat)
        pooled = out.mean(dim=1)  # Global temporal average pooling
        return self.classifier(pooled).squeeze(-1)


def _create_windows(
    df: pd.DataFrame,
    window_size: int = 128,
    stride: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for _, grp in df.groupby("specimen_id", sort=True):
        arr = grp[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float32)
        # Center each axis per specimen
        arr = arr - np.mean(arr, axis=0, keepdims=True)
        label = int(grp["anomaly_label"].iloc[0])
        for start in range(0, len(arr) - window_size + 1, stride):
            X_list.append(arr[start : start + window_size])
            y_list.append(label)

    return np.stack(X_list), np.array(y_list, dtype=np.float32)


def train_sequence_dl(config_path: str = "config.yaml") -> Dict[str, float]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    dl_cfg = cfg["ml_dl_prognostics"]
    csv_path = Path(cfg["paths"]["sensor_logs_dir"]) / "vibration_dataset.csv"
    df = pd.read_csv(csv_path)

    X, y = _create_windows(
        df,
        window_size=int(dl_cfg["window_size"]),
        stride=int(dl_cfg["window_stride"]),
    )

    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    val_len = max(16, int(0.22 * len(dataset)))
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_ds, batch_size=int(dl_cfg["dl_batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(dl_cfg["dl_batch_size"]), shuffle=False)

    device = torch.device("cuda" if (cfg["project"]["device"] == "auto" and torch.cuda.is_available()) else "cpu")
    model = CNNBiLSTM(in_channels=3, hidden_dim=48).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(dl_cfg["dl_lr"]), weight_decay=1e-4)

    weights_path = Path(dl_cfg["sequence_dl_path"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    best_auroc = -1.0
    best_metrics: Dict[str, float] = {}
    epochs = int(dl_cfg["dl_epochs"])

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        all_probs, all_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                probs = torch.sigmoid(model(xb)).cpu().numpy()
                all_probs.extend(probs.tolist())
                all_targets.extend(yb.numpy().tolist())

        preds = [1 if p >= 0.5 else 0 for p in all_probs]
        auroc = float(roc_auc_score(all_targets, all_probs)) if len(set(all_targets)) > 1 else 1.0
        f1 = float(f1_score(all_targets, preds, zero_division=0))
        prec = float(precision_score(all_targets, preds, zero_division=0))
        rec = float(recall_score(all_targets, preds, zero_division=0))

        if auroc >= best_auroc:
            best_auroc = auroc
            best_metrics = {
                "auroc": round(auroc, 4),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
            }
            torch.save(model.state_dict(), weights_path)

    metrics_path = Path(cfg["paths"]["processed_data_dir"]) / "sequence_dl_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"[DL-Train] 1D-CNN+Bi-LSTM trained -> {best_metrics}")
    return best_metrics


class SequenceAnomalyDetector:
    """Inference wrapper for 1D-CNN + Bi-LSTM vibration anomaly & stiffness degradation."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        dl_cfg = cfg["ml_dl_prognostics"]
        self.window_size = int(dl_cfg["window_size"])
        self.device = torch.device(
            "cuda" if (cfg["project"]["device"] == "auto" and torch.cuda.is_available()) else "cpu"
        )
        self.model = CNNBiLSTM(in_channels=3, hidden_dim=48).to(self.device)
        weights_path = Path(dl_cfg["sequence_dl_path"])
        self.loaded = False
        if weights_path.exists():
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=True))
            self.loaded = True
        self.model.eval()

    def predict(self, df_sensor: pd.DataFrame) -> Dict[str, Any]:
        arr = df_sensor[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float32)
        arr = arr - np.mean(arr, axis=0, keepdims=True)

        if len(arr) < self.window_size:
            pad_len = self.window_size - len(arr)
            arr = np.pad(arr, ((0, pad_len), (0, 0)), mode="edge")

        # Evaluate across sliding windows
        windows = []
        stride = max(16, self.window_size // 2)
        for s in range(0, len(arr) - self.window_size + 1, stride):
            windows.append(arr[s : s + self.window_size])
        if not windows:
            windows.append(arr[: self.window_size])

        x_t = torch.from_numpy(np.stack(windows)).to(self.device)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x_t)).cpu().numpy()

        anomaly_prob = float(np.mean(probs))
        # Stiffness degradation score inversely tracks healthy vibration stability
        stiffness_loss_pct = round(float(np.clip(anomaly_prob * 32.0, 1.5, 42.0)), 2)

        return {
            "anomaly_probability": round(anomaly_prob, 4),
            "anomaly_detected": bool(anomaly_prob >= 0.5),
            "estimated_stiffness_loss_pct": stiffness_loss_pct,
            "dl_model_loaded": self.loaded,
        }


if __name__ == "__main__":
    train_sequence_dl()
