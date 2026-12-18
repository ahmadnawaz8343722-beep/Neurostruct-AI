"""
Synthetic Multimodal Data Generator for NeuroStruct-AI.

Generates:
1. High-contrast concrete surface images + pixel-accurate binary crack masks
   (hairline, moderate, and severe branching cracks).
2. 3-axis accelerometer vibration time-series CSVs with modal frequency shifts,
   harmonic distortion, and coupled geometric crack metadata for RUL & anomaly ML/DL.
3. Comprehensive ACI 224R-01 & ACI 562 structural building-code corpus text files
   with explicit section/clause numbers for hybrid RAG citation.
"""

from __future__ import annotations

import os
import math
import random
from pathlib import Path
from typing import Tuple, List

import yaml
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _generate_concrete_background(size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a realistic textured concrete surface in RGB uint8."""
    base_val = rng.integers(135, 180)
    # Multi-scale noise for concrete aggregate look
    fine = rng.normal(0, 10, (size, size))
    coarse_small = rng.normal(0, 14, (size // 8, size // 8))
    coarse_img = Image.fromarray(np.clip(coarse_small + 128, 0, 255).astype(np.uint8)).resize(
        (size, size), resample=Image.BILINEAR
    )
    coarse = np.asarray(coarse_img, dtype=np.float32) - 128.0

    # Subtle directional lighting gradient
    grad_x = np.linspace(-10, 10, size)[None, :]
    grad_y = np.linspace(-8, 8, size)[:, None]

    gray = base_val + fine + coarse + grad_x + grad_y
    gray = np.clip(gray, 40, 240).astype(np.uint8)

    # Slight warm/cool concrete tint
    r = np.clip(gray.astype(np.int16) + rng.integers(-4, 5), 0, 255).astype(np.uint8)
    g = np.clip(gray.astype(np.int16) + rng.integers(-3, 4), 0, 255).astype(np.uint8)
    b = np.clip(gray.astype(np.int16) + rng.integers(-6, 3), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _random_crack_path(
    size: int,
    rng: np.random.Generator,
    n_steps: int = 90,
) -> List[Tuple[float, float]]:
    """Generate a jagged random-walk crack polyline across the image."""
    horizontal = rng.random() > 0.45
    if horizontal:
        x, y = float(rng.integers(5, 25)), float(rng.integers(40, size - 40))
        angle = rng.uniform(-0.25, 0.25)
    else:
        x, y = float(rng.integers(40, size - 40)), float(rng.integers(5, 25))
        angle = math.pi / 2 + rng.uniform(-0.25, 0.25)

    pts = [(x, y)]
    step_len = (size - 20) / n_steps
    for _ in range(n_steps):
        angle += rng.normal(0, 0.28)
        x += math.cos(angle) * step_len
        y += math.sin(angle) * step_len
        x = float(np.clip(x, 2, size - 3))
        y = float(np.clip(y, 2, size - 3))
        pts.append((x, y))
    return pts


def generate_crack_sample(
    size: int,
    severity: str,
    rng: np.random.Generator,
) -> Tuple[Image.Image, Image.Image]:
    """Generate a concrete image + binary crack mask for a given severity."""
    bg = _generate_concrete_background(size, rng)
    img = Image.fromarray(bg, mode="RGB")
    mask = Image.new("L", (size, size), 0)

    draw_img = ImageDraw.Draw(img)
    draw_mask = ImageDraw.Draw(mask)

    if severity == "hairline":
        width_range = (1, 2)
        n_branches = 1
        darkness = (45, 75)
    elif severity == "moderate":
        width_range = (2, 4)
        n_branches = 2
        darkness = (28, 55)
    else:  # severe
        width_range = (4, 7)
        n_branches = 3
        darkness = (15, 38)

    main_pts = _random_crack_path(size, rng, n_steps=85)
    for i in range(len(main_pts) - 1):
        w = int(rng.integers(width_range[0], width_range[1] + 1))
        c_val = int(rng.integers(darkness[0], darkness[1]))
        draw_img.line([main_pts[i], main_pts[i + 1]], fill=(c_val, c_val, c_val), width=w)
        draw_mask.line([main_pts[i], main_pts[i + 1]], fill=255, width=w)

    # Add secondary branches
    for _ in range(n_branches):
        if len(main_pts) < 20:
            continue
        start_idx = int(rng.integers(15, len(main_pts) - 15))
        bx, by = main_pts[start_idx]
        b_angle = rng.uniform(0, 2 * math.pi)
        b_pts = [(bx, by)]
        for _ in range(int(rng.integers(18, 35))):
            b_angle += rng.normal(0, 0.35)
            bx = float(np.clip(bx + math.cos(b_angle) * 3.0, 2, size - 3))
            by = float(np.clip(by + math.sin(b_angle) * 3.0, 2, size - 3))
            b_pts.append((bx, by))
        bw = max(1, width_range[0])
        for i in range(len(b_pts) - 1):
            c_val = int(rng.integers(darkness[0], darkness[1] + 10))
            draw_img.line([b_pts[i], b_pts[i + 1]], fill=(c_val, c_val, c_val), width=bw)
            draw_mask.line([b_pts[i], b_pts[i + 1]], fill=255, width=bw)

    # Slight anti-aliasing blur on RGB image only (keep mask crisp binary)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.45))
    return img, mask


def generate_crack_dataset(cfg: dict, n_samples: int = 42) -> None:
    img_dir = Path(cfg["paths"]["crack_images_dir"])
    mask_dir = Path(cfg["paths"]["crack_masks_dir"])
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    size = int(cfg["cv_cnn"]["image_size"])
    rng = np.random.default_rng(cfg["project"]["seed"])
    severities = ["hairline", "moderate", "severe"]

    for idx in range(n_samples):
        sev = severities[idx % len(severities)]
        img, mask = generate_crack_sample(size, sev, rng)
        fname = f"crack_{idx:03d}_{sev}.png"
        img.save(img_dir / fname)
        mask.save(mask_dir / fname)

    # Dedicated demo images for the web studio & quick tests
    demo_severe, demo_severe_m = generate_crack_sample(size, "severe", rng)
    demo_severe.save(img_dir / "demo_bridge_pier_severe.png")
    demo_severe_m.save(mask_dir / "demo_bridge_pier_severe.png")

    demo_hairline, demo_hairline_m = generate_crack_sample(size, "hairline", rng)
    demo_hairline.save(img_dir / "demo_deck_hairline.png")
    demo_hairline_m.save(mask_dir / "demo_deck_hairline.png")

    print(f"[DataGen] Generated {n_samples + 2} synthetic crack images & masks in {img_dir}")


def _simulate_vibration_series(
    n_points: int,
    fs: float,
    health_ratio: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate 3-axis accelerometer signal (g) where stiffness degradation
    (lower health_ratio in [0.1, 1.0]) shifts modal frequencies downward and
    increases amplitude, harmonic distortion, and impulsive micro-cracking bursts.
    """
    t = np.arange(n_points) / fs
    # Healthy natural frequencies: 22 Hz, 48 Hz, 76 Hz
    freq_shift = 0.65 + 0.35 * health_ratio
    f1 = 22.0 * freq_shift
    f2 = 48.0 * freq_shift
    f3 = 76.0 * freq_shift

    amp_scale = 1.0 + 1.9 * (1.0 - health_ratio)
    noise_std = 0.04 + 0.14 * (1.0 - health_ratio)

    ax = (
        amp_scale * 0.35 * np.sin(2 * np.pi * f1 * t)
        + amp_scale * 0.18 * np.sin(2 * np.pi * f2 * t + 0.4)
        + rng.normal(0, noise_std, n_points)
    )
    ay = (
        amp_scale * 0.28 * np.sin(2 * np.pi * f1 * t + 1.1)
        + amp_scale * 0.22 * np.sin(2 * np.pi * f3 * t)
        + rng.normal(0, noise_std, n_points)
    )
    az = (
        1.0  # 1g gravity baseline
        + amp_scale * 0.45 * np.sin(2 * np.pi * f1 * t + 0.2)
        + amp_scale * 0.25 * np.sin(2 * np.pi * f2 * t)
        + rng.normal(0, noise_std * 1.1, n_points)
    )

    # Add non-linear harmonic & impulse spikes when damaged
    if health_ratio < 0.65:
        n_impulses = int((1.0 - health_ratio) * 14)
        impulse_idx = rng.integers(5, n_points - 5, size=n_impulses)
        for idx in impulse_idx:
            burst = (1.0 - health_ratio) * rng.uniform(0.6, 1.4)
            az[idx : idx + 3] += burst * np.array([1.0, -0.6, 0.3])
            ax[idx : idx + 3] += burst * 0.5 * np.array([0.8, -0.4, 0.2])

    return ax, ay, az


def generate_sensor_dataset(cfg: dict, n_specimens: int = 45) -> None:
    sensor_dir = Path(cfg["paths"]["sensor_logs_dir"])
    sensor_dir.mkdir(parents=True, exist_ok=True)

    fs = float(cfg["ml_dl_prognostics"]["sampling_rate_hz"])
    points_per_specimen = 512
    rng = np.random.default_rng(cfg["project"]["seed"] + 1)

    rows = []
    for spec_id in range(n_specimens):
        # 0: Healthy (0.78-1.0), 1: Moderate (0.42-0.75), 2: Critical (0.12-0.40)
        tier = spec_id % 3
        if tier == 0:
            health = float(rng.uniform(0.78, 1.0))
            max_crack_mm = float(rng.uniform(0.04, 0.14))
            crack_len_mm = float(rng.uniform(12.0, 45.0))
            crack_density = float(rng.uniform(0.002, 0.009))
            rul_days = float(rng.uniform(1200, 2600))
            severity_label = 0
            anomaly_label = 0
        elif tier == 1:
            health = float(rng.uniform(0.42, 0.75))
            max_crack_mm = float(rng.uniform(0.18, 0.36))
            crack_len_mm = float(rng.uniform(60.0, 140.0))
            crack_density = float(rng.uniform(0.012, 0.032))
            rul_days = float(rng.uniform(300, 950))
            severity_label = 1
            anomaly_label = 1
        else:
            health = float(rng.uniform(0.12, 0.40))
            max_crack_mm = float(rng.uniform(0.42, 1.15))
            crack_len_mm = float(rng.uniform(150.0, 320.0))
            crack_density = float(rng.uniform(0.038, 0.085))
            rul_days = float(rng.uniform(15, 220))
            severity_label = 2
            anomaly_label = 1

        ax, ay, az = _simulate_vibration_series(points_per_specimen, fs, health, rng)
        t = np.arange(points_per_specimen) / fs

        for i in range(points_per_specimen):
            rows.append(
                {
                    "specimen_id": f"SPEC_{spec_id:03d}",
                    "timestamp_s": round(float(t[i]), 5),
                    "acc_x": round(float(ax[i]), 6),
                    "acc_y": round(float(ay[i]), 6),
                    "acc_z": round(float(az[i]), 6),
                    "max_crack_width_mm": round(max_crack_mm, 4),
                    "crack_length_mm": round(crack_len_mm, 2),
                    "crack_density": round(crack_density, 5),
                    "health_index": round(health, 4),
                    "rul_days": round(rul_days, 1),
                    "severity_label": severity_label,
                    "anomaly_label": anomaly_label,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(sensor_dir / "vibration_dataset.csv", index=False)

    # Save 2 standalone demo sensor CSVs for API / Web / Dashboard testing
    for name, h_val in [("demo_sensor_healthy.csv", 0.91), ("demo_sensor_critical.csv", 0.22)]:
        ax, ay, az = _simulate_vibration_series(256, fs, h_val, rng)
        t = np.arange(256) / fs
        demo_df = pd.DataFrame(
            {
                "timestamp_s": np.round(t, 5),
                "acc_x": np.round(ax, 6),
                "acc_y": np.round(ay, 6),
                "acc_z": np.round(az, 6),
            }
        )
        demo_df.to_csv(sensor_dir / name, index=False)

    print(f"[DataGen] Generated {len(df)} vibration rows across {n_specimens} specimens in {sensor_dir}")


def generate_aci_corpus(cfg: dict) -> None:
    aci_dir = Path(cfg["paths"]["aci_docs_dir"])
    aci_dir.mkdir(parents=True, exist_ok=True)

    aci_224r = """
ACI 224R-01: Control of Cracking in Concrete Structures

Section 1.1 - Scope and Significance of Cracking
Cracking in reinforced and prestressed concrete structures occurs whenever tensile stresses exceed the tensile strength of concrete. While micro-cracking is expected under service loads, excessive crack widths accelerate chloride ingress, carbonation, and reinforcing steel corrosion, reducing structural serviceability and Remaining Useful Life (RUL).

Section 4.1 - Tolerable Crack Widths in Reinforced Concrete (Table 4.1)
Under service load conditions, ACI 224R-01 Table 4.1 specifies the following maximum tolerable crack widths for reinforced concrete based on exposure condition:
- Dry air or protective membrane: 0.41 mm (0.016 in.)
- Humidity, moist air, or soil exposure: 0.30 mm (0.012 in.)
- Deicing chemicals exposure: 0.18 mm (0.007 in.)
- Seawater and seawater spray, wetting and drying: 0.15 mm (0.006 in.)
- Water-retaining structures (excluding non-pressure pipes): 0.10 mm (0.004 in.)
When measured surface crack widths exceed these exposure thresholds, immediate durability assessment and targeted crack sealing or structural rehabilitation are required.

Section 4.2 - Flexural and Direct Tension Crack Control
Flexural crack width is primarily controlled by limiting reinforcement bar spacing and steel stress under service loads, as well as maintaining adequate concrete cover. In aggressive marine or deicing environments, crack widths exceeding 0.18 mm significantly increase corrosion current density in embedded rebar.

Section 5.3 - Crack Repair Methods: Epoxy Injection
For dormant structural cracks ranging from 0.05 mm to 6.0 mm in width where structural tensile strength restoration is required, low-viscosity two-component epoxy resin injection per ACI 224.1R is recommended. Surfaces must be cleaned of laitance, oil, and loose debris, injection ports installed at spacings equal to member thickness, and pressure-injected until full penetration is verified.

Section 5.4 - Routing and Sealing for Active or Non-Structural Cracks
For active cracks undergoing thermal or cyclic fatigue movement, rigid epoxy injection may cause secondary cracking adjacent to the repair. Routing a V-groove (6 mm to 25 mm wide) and sealing with an elastomeric polyurethane or silicone sealant accommodates cyclic movement while preventing moisture and chloride ingress.
""".strip()

    aci_562 = """
ACI 562-19: Code Requirements for Assessment, Repair, and Rehabilitation of Existing Concrete Structures

Section 4.3 - Preliminary Structural Assessment and Condition Survey
A preliminary assessment shall establish the structural system, identify visible deterioration including crack mapping (maximum width, total length, crack density, and orientation), and evaluate dynamic response characteristics such as fundamental frequency shifts and stiffness degradation.

Section 5.2 - Structural Analysis and Strength Evaluation
When crack widths exceed ACI 224R-01 serviceability limits or vibration monitoring indicates a fundamental natural frequency drop greater than 10% (stiffness loss exceeding 19%), a detailed structural analysis is mandatory. Reduced effective moment of inertia and corroded reinforcement cross-section must be incorporated into capacity calculations.

Section 6.1 - Corrosion Mitigation and Durability Rehabilitation
Where cracks exceed 0.30 mm in moist environments or 0.15 mm in seawater/deicing exposure, chloride penetration testing and half-cell potential mapping should be performed. Remediation includes cathodic protection, migrating corrosion inhibitors, or polymer-modified cementitious overlays.

Section 6.4 - Externally Bonded Fiber-Reinforced Polymer (FRP) Strengthening
For structural members exhibiting severe flexural or shear cracking (crack width > 0.41 mm) coupled with stiffness degradation or low Remaining Useful Life (RUL < 180 days), externally bonded Carbon Fiber Reinforced Polymer (CFRP) laminates or wraps designed in accordance with ACI 440.2R may be applied after epoxy crack injection to restore flexural/shear capacity and arrest crack propagation.

Section 7.2 - Post-Repair Monitoring and Inspection Intervals
Following structural rehabilitation, continuous or periodic Structural Health Monitoring (SHM) using tri-axial accelerometers and optical crack metrology is recommended. Critical members with RUL under 365 days shall be placed on 30-day inspection cycles with automated vibration anomaly alerting until modal stiffness stabilizes.
""".strip()

    (aci_dir / "ACI_224R_01_Crack_Control.txt").write_text(aci_224r, encoding="utf-8")
    (aci_dir / "ACI_562_19_Assessment_Repair.txt").write_text(aci_562, encoding="utf-8")
    print(f"[DataGen] Generated ACI 224R-01 & ACI 562-19 corpus in {aci_dir}")


def main() -> None:
    cfg = load_config()
    generate_crack_dataset(cfg, n_samples=42)
    generate_sensor_dataset(cfg, n_specimens=45)
    generate_aci_corpus(cfg)
    print("[DataGen] All synthetic multimodal datasets generated successfully.")


if __name__ == "__main__":
    main()
