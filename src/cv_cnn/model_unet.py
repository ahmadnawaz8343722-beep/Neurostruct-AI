"""
Custom Attention U-Net (PyTorch) for Pixel-Level Structural Crack Segmentation
with built-in Grad-CAM explainability hook.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double 3x3 Convolution + BatchNorm + ReLU block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionGate(nn.Module):
    """Additive soft-attention gate for skip connections (Oktay et al.)."""

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha


class AttentionUNet(nn.Module):
    """
    4-level Attention U-Net for concrete crack segmentation with
    Grad-CAM activation/gradient hooks on the bottleneck layer.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_filters: int = 32,
    ) -> None:
        super().__init__()
        f1, f2, f3, f4 = base_filters, base_filters * 2, base_filters * 4, base_filters * 8

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = ConvBlock(in_channels, f1)
        self.enc2 = ConvBlock(f1, f2)
        self.enc3 = ConvBlock(f2, f3)
        self.bottleneck = ConvBlock(f3, f4)

        self.up3 = nn.ConvTranspose2d(f4, f3, kernel_size=2, stride=2)
        self.att3 = AttentionGate(f_g=f3, f_l=f3, f_int=f2)
        self.dec3 = ConvBlock(f3 * 2, f3)

        self.up2 = nn.ConvTranspose2d(f3, f2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(f_g=f2, f_l=f2, f_int=f1)
        self.dec2 = ConvBlock(f2 * 2, f2)

        self.up1 = nn.ConvTranspose2d(f2, f1, kernel_size=2, stride=2)
        self.att1 = AttentionGate(f_g=f1, f_l=f1, f_int=max(8, f1 // 2))
        self.dec1 = ConvBlock(f1 * 2, f1)

        self.head = nn.Conv2d(f1, out_channels, kernel_size=1)

        # Grad-CAM storage
        self._gradcam_activations: Optional[torch.Tensor] = None
        self._gradcam_gradients: Optional[torch.Tensor] = None

    def _save_gradients(self, grad: torch.Tensor) -> None:
        self._gradcam_gradients = grad

    def forward(self, x: torch.Tensor, register_gradcam: bool = False) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        if register_gradcam and b.requires_grad:
            self._gradcam_activations = b
            b.register_hook(self._save_gradients)

        d3 = self.up3(b)
        e3_att = self.att3(d3, e3)
        d3 = self.dec3(torch.cat([e3_att, d3], dim=1))

        d2 = self.up2(d3)
        e2_att = self.att2(d2, e2)
        d2 = self.dec2(torch.cat([e2_att, d2], dim=1))

        d1 = self.up1(d2)
        e1_att = self.att1(d1, e1)
        d1 = self.dec1(torch.cat([e1_att, d1], dim=1))

        return self.head(d1)

    def compute_gradcam(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run a forward + backward pass on positive crack logits to produce:
        - prob_map: (H, W) float32 probability map in [0, 1]
        - cam_map: (H, W) float32 Grad-CAM heatmap in [0, 1]
        """
        was_training = self.training
        self.eval()
        self.zero_grad()

        x_req = x.clone().detach().requires_grad_(True)
        logits = self.forward(x_req, register_gradcam=True)
        probs = torch.sigmoid(logits)

        # Backprop sum of top-activated crack logits
        target = (logits * (probs > 0.35).float().detach()).sum()
        if target.abs().item() < 1e-6:
            target = logits.sum()
        target.backward()

        acts = self._gradcam_activations
        grads = self._gradcam_gradients

        if acts is not None and grads is not None:
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
            cam_np = cam.squeeze().detach().cpu().numpy()
            if cam_np.max() > 1e-8:
                cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)
        else:
            cam_np = probs.squeeze().detach().cpu().numpy()

        prob_np = probs.squeeze().detach().cpu().numpy().astype(np.float32)
        if was_training:
            self.train()
        return prob_np, cam_np.astype(np.float32)


class DiceBCELoss(nn.Module):
    """Combined Soft Dice + Binary Cross Entropy loss for thin crack structures."""

    def __init__(self, dice_weight: float = 0.6, bce_weight: float = 0.4) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        smooth = 1.0
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + smooth) / (union + smooth)).mean()
        return self.dice_weight * dice_loss + self.bce_weight * bce_loss
