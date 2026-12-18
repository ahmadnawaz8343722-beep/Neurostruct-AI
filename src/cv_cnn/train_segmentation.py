"""
Training & Evaluation Loop for Attention U-Net Crack Segmentation.
Automatically discovers and matches real Crack500 image-mask pairs inside
`data/raw/` (ignoring non-image/non-mask files), resizes to 256x256,
computes IoU, Dice Score, Precision, and Recall, and saves weights to `models/`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import yaml
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from src.cv_cnn.model_unet import AttentionUNet, DiceBCELoss


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def discover_image_mask_pairs(raw_dir: Path, cfg: dict) -> List[Tuple[Path, Path]]:
    """
    Automatically match each image file with its corresponding binary mask file
    inside `data/raw/` (ignoring any non-image/non-mask files).
    Prioritizes `data/raw/images` + `data/raw/masks` (Crack500) if present,
    falling back to configured synthetic `crack_images` + `crack_masks`.
    """
    raw_dir = Path(raw_dir)
    candidates = [
        (raw_dir / "images", raw_dir / "masks"),
        (Path(cfg["paths"]["crack_images_dir"]), Path(cfg["paths"]["crack_masks_dir"])),
    ]

    for img_dir, mask_dir in candidates:
        if img_dir.exists() and mask_dir.exists():
            mask_by_stem: Dict[str, Path] = {}
            for mp in sorted(mask_dir.iterdir()):
                if mp.is_file() and mp.suffix.lower() in IMAGE_EXTS:
                    mask_by_stem[mp.stem.lower()] = mp

            pairs: List[Tuple[Path, Path]] = []
            for ip in sorted(img_dir.iterdir()):
                if ip.is_file() and ip.suffix.lower() in IMAGE_EXTS:
                    mp = mask_by_stem.get(ip.stem.lower())
                    if mp is not None:
                        pairs.append((ip, mp))

            if pairs:
                print(f"[CV-Data] Matched {len(pairs)} image-mask pairs from {img_dir} & {mask_dir}")
                return pairs

    # Generic recursive scan inside data/raw/ if custom folder names are used
    all_imgs = [
        p for p in sorted(raw_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    mask_candidates = [p for p in all_imgs if "mask" in p.parent.name.lower() or "_mask" in p.stem.lower()]
    img_candidates = [p for p in all_imgs if p not in mask_candidates]

    mask_map = {p.stem.lower().replace("_mask", ""): p for p in mask_candidates}
    pairs = []
    for ip in img_candidates:
        mp = mask_map.get(ip.stem.lower())
        if mp is not None:
            pairs.append((ip, mp))

    if not pairs:
        raise FileNotFoundError(f"No matched image-mask pairs found inside {raw_dir}")

    print(f"[CV-Data] Recursively matched {len(pairs)} image-mask pairs inside {raw_dir}")
    return pairs


class CrackSegmentationDataset(Dataset):
    """Loads paired concrete crack images and binary masks resized to (image_size, image_size)."""

    def __init__(self, pairs: List[Tuple[Path, Path]], image_size: int = 256) -> None:
        self.pairs = pairs
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]
        img = Image.open(img_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        mask = Image.open(mask_path).convert("L").resize(
            (self.image_size, self.image_size), Image.NEAREST
        )

        img_np = np.asarray(img, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(img_np).permute(2, 0, 1)  # (3, H, W)

        mask_np = (np.asarray(mask, dtype=np.float32) > 127.5).astype(np.float32)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0)  # (1, H, W)
        return img_t, mask_t


def compute_segmentation_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute IoU, Dice, Precision, and Recall over a batch."""
    pred_bin = (torch.sigmoid(preds) > threshold).float()
    tp = (pred_bin * targets).sum().item()
    fp = (pred_bin * (1.0 - targets)).sum().item()
    fn = ((1.0 - pred_bin) * targets).sum().item()

    eps = 1e-7
    iou = tp / (tp + fp + fn + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }


def train_unet(config_path: str = "config.yaml", max_epochs: int | None = None) -> Dict[str, float]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["project"]["seed"])
    np.random.seed(cfg["project"]["seed"])

    device_cfg = cfg["project"]["device"]
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg)

    cv_cfg = cfg["cv_cnn"]
    pairs = discover_image_mask_pairs(Path(cfg["paths"]["raw_data_dir"]), cfg)
    dataset = CrackSegmentationDataset(pairs=pairs, image_size=int(cv_cfg["image_size"]))

    val_len = max(4, int(0.15 * len(dataset)))
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(cfg["project"]["seed"])
    )

    batch_size = 4 if device.type == "cpu" else int(cv_cfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = AttentionUNet(
        in_channels=int(cv_cfg["in_channels"]),
        out_channels=int(cv_cfg["out_channels"]),
        base_filters=int(cv_cfg["base_filters"]),
    ).to(device)

    criterion = DiceBCELoss(
        dice_weight=float(cv_cfg["dice_weight"]),
        bce_weight=float(cv_cfg["bce_weight"]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cv_cfg["learning_rate"]), weight_decay=1e-4)

    weights_path = Path(cv_cfg["weights_path"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    best_dice = -1.0
    best_metrics: Dict[str, float] = {}

    epochs = max_epochs if max_epochs is not None else (
        6 if (device.type == "cpu" and len(dataset) > 200) else int(cv_cfg["epochs"])
    )
    print(
        f"[CV-Train] Training Attention U-Net on {device} for {epochs} epochs "
        f"({train_len} train / {val_len} val, batch_size={batch_size})"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= max(1, train_len)

        model.eval()
        val_metrics: List[Dict[str, float]] = []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                val_metrics.append(
                    compute_segmentation_metrics(logits, masks, threshold=float(cv_cfg["threshold"]))
                )

        avg_m = {k: float(np.mean([m[k] for m in val_metrics])) for k in val_metrics[0]}
        dt = time.perf_counter() - t0
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({dt:.1f}s) | Loss: {train_loss:.4f} | "
            f"Val IoU: {avg_m['iou']:.4f} | Dice: {avg_m['dice']:.4f} | "
            f"Prec: {avg_m['precision']:.4f} | Rec: {avg_m['recall']:.4f}",
            flush=True,
        )

        if avg_m["dice"] >= best_dice:
            best_dice = avg_m["dice"]
            best_metrics = avg_m
            torch.save(model.state_dict(), weights_path)

    metrics_out = Path(cfg["paths"]["processed_data_dir"]) / "cv_metrics.json"
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"[CV-Train] Saved best Attention U-Net weights to {weights_path} (Dice={best_dice:.4f})")
    return best_metrics


if __name__ == "__main__":
    train_unet()
