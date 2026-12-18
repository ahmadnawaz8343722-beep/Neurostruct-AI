"""
Crack Metrology & High-Contrast Visual Overlay Generator.

Combines:
1. Attention U-Net pixel segmentation + Grad-CAM explainability.
2. OpenCV morphological skeletonization (Zhang-Suen / morphological thinning).
3. Euclidean Distance Transform (EDT) for local half-width -> full-width (px).
4. Pinhole Camera Calibration to convert pixels to physical millimeters (mm).
5. High-contrast neon emerald/cyan segmentation overlay + Grad-CAM heatmap overlay.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from src.cv_cnn.model_unet import AttentionUNet


def morphological_skeleton(binary_mask: np.ndarray) -> np.ndarray:
    """Compute 1-pixel morphological skeleton of a binary mask (0/255 uint8)."""
    img = (binary_mask > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skel


def compute_crack_metrology(
    binary_mask: np.ndarray,
    mm_per_pixel: float,
) -> Dict[str, Any]:
    """
    Extract quantitative physical crack geometry using Euclidean Distance Transform
    along the morphological skeleton.
    """
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    crack_pixels = int(np.count_nonzero(mask_u8))
    total_pixels = int(mask_u8.shape[0] * mask_u8.shape[1])
    crack_density = float(crack_pixels / max(1, total_pixels))

    if crack_pixels == 0:
        return {
            "max_crack_width_mm": 0.0,
            "mean_crack_width_mm": 0.0,
            "crack_length_mm": 0.0,
            "crack_area_mm2": 0.0,
            "crack_density": 0.0,
            "crack_pixel_count": 0,
            "skeleton_pixel_count": 0,
            "dominant_orientation": "None",
        }

    # Euclidean distance transform gives distance from each crack pixel to nearest background
    dist_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    skel = morphological_skeleton(mask_u8)
    skel_pts = np.where(skel > 0)

    if len(skel_pts[0]) > 0:
        half_widths_px = dist_map[skel_pts]
        full_widths_px = 2.0 * half_widths_px
        skel_count = int(len(skel_pts[0]))
    else:
        full_widths_px = 2.0 * dist_map[mask_u8 > 0]
        skel_count = max(1, int(np.sqrt(crack_pixels)))

    max_width_px = float(np.max(full_widths_px)) if len(full_widths_px) > 0 else 0.0
    mean_width_px = float(np.mean(full_widths_px)) if len(full_widths_px) > 0 else 0.0

    # Orientation via image moments / PCA of crack coordinates
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) > 5:
        coords = np.column_stack([xs, ys]).astype(np.float32)
        cov = np.cov(coords, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        angle_deg = abs(float(np.degrees(np.arctan2(principal[1], principal[0]))))
        if angle_deg < 25 or angle_deg > 155:
            orientation = "Horizontal (Flexural/Bending)"
        elif 65 < angle_deg < 115:
            orientation = "Vertical (Shear/Axial)"
        else:
            orientation = "Diagonal (Shear-Tension)"
    else:
        orientation = "Localized Micro-Crack"

    return {
        "max_crack_width_mm": round(max_width_px * mm_per_pixel, 4),
        "mean_crack_width_mm": round(mean_width_px * mm_per_pixel, 4),
        "crack_length_mm": round(skel_count * mm_per_pixel, 2),
        "crack_area_mm2": round(crack_pixels * (mm_per_pixel ** 2), 2),
        "crack_density": round(crack_density, 5),
        "crack_pixel_count": crack_pixels,
        "skeleton_pixel_count": skel_count,
        "dominant_orientation": orientation,
    }


def generate_visual_overlays(
    orig_rgb: np.ndarray,
    binary_mask: np.ndarray,
    gradcam_map: np.ndarray,
    metrology: Dict[str, Any],
    output_dir: Path,
    prefix: Optional[str] = None,
) -> Dict[str, str]:
    """
    Generate high-contrast neon/heatmap overlays for UI & PDF reports:
    1. original_path: Clean resized RGB input
    2. segmentation_overlay_path: Neon cyan/emerald mask + glowing skeleton centerline + HUD annotations
    3. gradcam_overlay_path: Inferno/Jet Grad-CAM attention heatmap blended over concrete
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = prefix or uuid.uuid4().hex[:8]

    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)

    # 1. Neon Segmentation Overlay
    seg_overlay = orig_bgr.copy()
    mask_bool = binary_mask > 0
    # Darken background slightly for high-contrast ConTech look
    seg_overlay = (seg_overlay.astype(np.float32) * 0.72).astype(np.uint8)

    # Neon cyan-emerald fill on crack region
    neon_layer = np.zeros_like(seg_overlay)
    neon_layer[mask_bool] = (212, 255, 0)  # BGR: bright cyan-emerald
    seg_overlay = cv2.addWeighted(seg_overlay, 1.0, neon_layer, 0.75, 0)

    # Glowing skeleton centerline in bright magenta/amber
    skel = morphological_skeleton((mask_bool.astype(np.uint8) * 255))
    seg_overlay[skel > 0] = (90, 220, 255)  # Warm gold-amber centerline

    # Add crisp HUD badge on top-left
    label_txt = f"MAX WIDTH: {metrology['max_crack_width_mm']:.2f} mm | LEN: {metrology['crack_length_mm']:.1f} mm"
    cv2.rectangle(seg_overlay, (6, 6), (min(seg_overlay.shape[1] - 6, 248), 26), (15, 23, 42), -1)
    cv2.putText(
        seg_overlay,
        label_txt,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (212, 255, 0),
        1,
        cv2.LINE_AA,
    )

    # 2. Grad-CAM Heatmap Overlay
    cam_u8 = np.clip(gradcam_map * 255.0, 0, 255).astype(np.uint8)
    cam_color = cv2.applyColorMap(cam_u8, cv2.COLORMAP_INFERNO)
    gradcam_overlay = cv2.addWeighted(orig_bgr, 0.52, cam_color, 0.48, 0)

    orig_path = output_dir / f"{tag}_original.png"
    seg_path = output_dir / f"{tag}_segmentation.png"
    cam_path = output_dir / f"{tag}_gradcam.png"

    cv2.imwrite(str(orig_path), orig_bgr)
    cv2.imwrite(str(seg_path), seg_overlay)
    cv2.imwrite(str(cam_path), gradcam_overlay)

    return {
        "original_path": str(orig_path),
        "segmentation_overlay_path": str(seg_path),
        "gradcam_overlay_path": str(cam_path),
    }


class CrackInspector:
    """High-level CV/CNN inference + metrology wrapper."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        cv_cfg = cfg["cv_cnn"]
        cam_cfg = cfg["camera_calibration"]

        self.image_size = int(cv_cfg["image_size"])
        self.threshold = float(cv_cfg["threshold"])
        self.mm_per_pixel = float(
            cam_cfg.get("default_mm_per_pixel")
            or (cam_cfg["working_distance_mm"] / cam_cfg["focal_length_px"])
        )

        device_cfg = cfg["project"]["device"]
        self.device = torch.device(
            "cuda" if (device_cfg == "auto" and torch.cuda.is_available()) else "cpu"
        )

        self.model = AttentionUNet(
            in_channels=int(cv_cfg["in_channels"]),
            out_channels=int(cv_cfg["out_channels"]),
            base_filters=int(cv_cfg["base_filters"]),
        ).to(self.device)

        weights_path = Path(cv_cfg["weights_path"])
        self.weights_loaded = False
        if weights_path.exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.weights_loaded = True
        self.model.eval()

    def _adaptive_fallback_mask(self, rgb: np.ndarray) -> np.ndarray:
        """Fallback morphological black-hat crack detector if model weights are missing."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, mask = cv2.threshold(blackhat, 22, 255, cv2.THRESH_BINARY)
        return (mask > 0).astype(np.uint8)

    def inspect_image(
        self,
        image_path: str | Path,
        mm_per_pixel: Optional[float] = None,
        output_dir: Optional[Path] = None,
        prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        scale = mm_per_pixel if mm_per_pixel is not None else self.mm_per_pixel
        pil_img = Image.open(image_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        rgb = np.asarray(pil_img, dtype=np.uint8)

        img_t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        prob_map, cam_map = self.model.compute_gradcam(img_t)

        if self.weights_loaded:
            binary_mask = (prob_map > self.threshold).astype(np.uint8)
        else:
            binary_mask = self._adaptive_fallback_mask(rgb)

        metrology = compute_crack_metrology(binary_mask, mm_per_pixel=scale)
        metrology["mm_per_pixel"] = round(scale, 5)
        metrology["cnn_confidence"] = round(
            float(np.mean(prob_map[binary_mask > 0])) if np.any(binary_mask > 0) else 0.92, 4
        )
        metrology["weights_loaded"] = self.weights_loaded

        out_dir = output_dir or Path(self.cfg["paths"]["overlays_dir"])
        overlays = generate_visual_overlays(
            orig_rgb=rgb,
            binary_mask=binary_mask,
            gradcam_map=cam_map,
            metrology=metrology,
            output_dir=out_dir,
            prefix=prefix,
        )

        return {
            "metrology": metrology,
            "overlays": overlays,
        }
