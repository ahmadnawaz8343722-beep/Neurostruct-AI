"""
Vibration Feature Engineering (Time-Domain + FFT Frequency-Domain)
and Multimodal Geometric Crack Feature Fusion.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


FEATURE_COLUMNS: List[str] = [
    # Time-domain 3-axis summary
    "rms_x", "rms_y", "rms_z", "rms_mag",
    "p2p_z", "crest_factor_z", "kurtosis_z", "skew_z", "zcr_z",
    # Frequency-domain (FFT on vertical/resultant axis)
    "dom_freq_hz", "spectral_centroid_hz", "spectral_entropy",
    "low_band_energy", "mid_band_energy", "high_band_energy", "peak_psd",
    # Geometric CV crack features (fused)
    "max_crack_width_mm", "crack_length_mm", "crack_density",
]


def compute_fft_spectrum(
    signal: np.ndarray,
    fs: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute single-sided FFT frequency & magnitude spectrum (DC removed)."""
    sig = signal.astype(np.float64) - np.mean(signal)
    n = len(sig)
    if n < 8:
        return np.array([0.0]), np.array([0.0])
    window = np.hanning(n)
    fft_vals = np.fft.rfft(sig * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mags = (2.0 / n) * np.abs(fft_vals)
    return freqs, mags


def extract_vibration_features(
    df_window: pd.DataFrame,
    fs: float = 200.0,
    crack_features: Dict[str, float] | None = None,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """
    Extract time-domain + FFT frequency-domain features from a 3-axis accelerometer
    DataFrame (columns: acc_x, acc_y, acc_z) and fuse with CV crack geometry.
    Returns (feature_dict, fft_payload_for_plotting).
    """
    ax = df_window["acc_x"].to_numpy(dtype=np.float64)
    ay = df_window["acc_y"].to_numpy(dtype=np.float64)
    az = df_window["acc_z"].to_numpy(dtype=np.float64)

    # Remove DC gravity offset for dynamic vibration analysis
    ax_d = ax - np.mean(ax)
    ay_d = ay - np.mean(ay)
    az_d = az - np.mean(az)
    mag = np.sqrt(ax_d ** 2 + ay_d ** 2 + az_d ** 2)

    rms_x = float(np.sqrt(np.mean(ax_d ** 2)))
    rms_y = float(np.sqrt(np.mean(ay_d ** 2)))
    rms_z = float(np.sqrt(np.mean(az_d ** 2)))
    rms_mag = float(np.sqrt(np.mean(mag ** 2)))

    p2p_z = float(np.ptp(az_d))
    peak_z = float(np.max(np.abs(az_d))) if len(az_d) else 0.0
    crest_z = float(peak_z / (rms_z + 1e-8))
    kurt_z = float(kurtosis(az_d, fisher=True)) if len(az_d) > 3 else 0.0
    skew_z = float(skew(az_d)) if len(az_d) > 3 else 0.0
    zcr_z = float(np.mean(np.abs(np.diff(np.signbit(az_d)).astype(np.float64)))) if len(az_d) > 1 else 0.0

    # FFT on vertical axis dynamic component
    freqs, mags = compute_fft_spectrum(az_d, fs=fs)
    psd = mags ** 2
    total_power = float(np.sum(psd)) + 1e-12

    dom_idx = int(np.argmax(mags))
    dom_freq = float(freqs[dom_idx])
    peak_psd = float(psd[dom_idx])
    spectral_centroid = float(np.sum(freqs * mags) / (np.sum(mags) + 1e-12))

    p_norm = psd / total_power
    p_nz = p_norm[p_norm > 1e-12]
    spectral_entropy = float(-np.sum(p_nz * np.log2(p_nz))) if len(p_nz) else 0.0

    low_band = float(np.sum(psd[(freqs >= 1.0) & (freqs < 25.0)]))
    mid_band = float(np.sum(psd[(freqs >= 25.0) & (freqs < 55.0)]))
    high_band = float(np.sum(psd[freqs >= 55.0]))

    cf = crack_features or {}
    feats = {
        "rms_x": rms_x,
        "rms_y": rms_y,
        "rms_z": rms_z,
        "rms_mag": rms_mag,
        "p2p_z": p2p_z,
        "crest_factor_z": crest_z,
        "kurtosis_z": kurt_z,
        "skew_z": skew_z,
        "zcr_z": zcr_z,
        "dom_freq_hz": dom_freq,
        "spectral_centroid_hz": spectral_centroid,
        "spectral_entropy": spectral_entropy,
        "low_band_energy": low_band,
        "mid_band_energy": mid_band,
        "high_band_energy": high_band,
        "peak_psd": peak_psd,
        "max_crack_width_mm": float(cf.get("max_crack_width_mm", 0.0)),
        "crack_length_mm": float(cf.get("crack_length_mm", 0.0)),
        "crack_density": float(cf.get("crack_density", 0.0)),
    }

    # Downsample FFT for lightweight JSON/Chart.js payload (max 80 bins)
    step = max(1, len(freqs) // 80)
    fft_payload = {
        "frequencies_hz": [round(float(v), 2) for v in freqs[::step]],
        "magnitudes": [round(float(v), 5) for v in mags[::step]],
    }
    return feats, fft_payload


def build_feature_table(
    vibration_csv: str | Any,
    fs: float = 200.0,
) -> pd.DataFrame:
    """Aggregate specimen-level multimodal features from vibration_dataset.csv."""
    df = pd.read_csv(vibration_csv)
    records = []
    for spec_id, grp in df.groupby("specimen_id", sort=True):
        crack_meta = {
            "max_crack_width_mm": float(grp["max_crack_width_mm"].iloc[0]),
            "crack_length_mm": float(grp["crack_length_mm"].iloc[0]),
            "crack_density": float(grp["crack_density"].iloc[0]),
        }
        feats, _ = extract_vibration_features(grp, fs=fs, crack_features=crack_meta)
        feats["specimen_id"] = spec_id
        feats["rul_days"] = float(grp["rul_days"].iloc[0])
        feats["severity_label"] = int(grp["severity_label"].iloc[0])
        feats["anomaly_label"] = int(grp["anomaly_label"].iloc[0])
        records.append(feats)
    return pd.DataFrame(records)
