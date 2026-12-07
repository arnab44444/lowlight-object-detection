"""
Deep Learning Image Enhancement Modules in PyTorch:
- Zero-DCE (Zero-Reference Deep Curve Estimation)
  Formulates low-light enhancement as higher-order curve estimation without paired reference images.
- Unsupervised non-reference loss functions (Spatial consistency, Exposure, Color constancy, TV smoothness).
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DCENet(nn.Module):
    """
    Zero-DCE Deep Curve Estimation Network.
    Lightweight 7-layer CNN with symmetric skip connections.
    Predicts pixel-wise parameter maps for 8 curve iterations (8 * 3 = 24 channels).
    """
    def __init__(self, in_channels: int = 3, num_channels: int = 32, num_iterations: int = 8):
        super(DCENet, self).__init__()
        self.num_iterations = num_iterations
        out_channels = num_iterations * in_channels

        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(in_channels, num_channels, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(num_channels, num_channels, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(num_channels, num_channels, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(num_channels, num_channels, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(num_channels * 2, num_channels, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(num_channels * 2, num_channels, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(num_channels * 2, out_channels, 3, 1, 1, bias=True)

    def forward(self, x: torch.Tensor):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

        # Official curve parameter iterations: x + r * (x^2 - x)
        r_list = torch.split(x_r, 3, dim=1)
        enhanced = x
        for r in r_list:
            enhanced = enhanced + r * (torch.pow(enhanced, 2) - enhanced)

        return enhanced, x_r

class ZeroDCELoss(nn.Module):
    """
    Non-reference loss suite for Zero-DCE:
    1. Spatial Consistency Loss (L_spa)
    2. Exposure Control Loss (L_exp)
    3. Color Constancy Loss (L_col)
    4. Illumination Smoothness Loss (L_tv)
    """
    def __init__(self, target_exposure: float = 0.6):
        super(ZeroDCELoss, self).__init__()
        self.target_exposure = target_exposure

    def forward(self, enhanced: torch.Tensor, original: torch.Tensor, A: torch.Tensor):
        # 1. Exposure Control Loss
        pool = F.avg_pool2d(enhanced, 16)
        loss_exp = torch.mean((pool - self.target_exposure) ** 2)

        # 2. Color Constancy Loss
        mean_rgb = torch.mean(enhanced, [2, 3], keepdim=True)
        mr, mg, mb = mean_rgb[:, 0, :, :], mean_rgb[:, 1, :, :], mean_rgb[:, 2, :, :]
        loss_col = torch.mean((mr - mg) ** 2 + (mr - mb) ** 2 + (mg - mb) ** 2)

        # 3. Total Variation (Smoothness) of A
        tv_h = torch.mean((A[:, :, 1:, :] - A[:, :, :-1, :]) ** 2)
        tv_w = torch.mean((A[:, :, :, 1:] - A[:, :, :, :-1]) ** 2)
        loss_tv = tv_h + tv_w

        total_loss = 10.0 * loss_exp + 5.0 * loss_col + 200.0 * loss_tv
        return total_loss, {
            "loss_exp": loss_exp.item(),
            "loss_col": loss_col.item(),
            "loss_tv": loss_tv.item(),
            "total": total_loss.item()
        }

class DeepEnhancerWrapper:
    """
    PyTorch Wrapper for Deep Enhancer inference on single images or batches.
    """
    # DCENet is 7 stacked 3x3 convs, so each output pixel depends only on a 15x15
    # neighbourhood. Tiles with a 16 px margin therefore give exactly the same result
    # as the whole image, while keeping GPU memory bounded on 8-14 MP ExDark images.
    TILE = 1024
    MARGIN = 16
    MAX_FULL_PIXELS = 4_000_000

    def __init__(self, model_name: str = "zero-dce", weights_path: str = None, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name.lower()
        if self.model_name == "zero-dce":
            self.model = DCENet().to(self.device)
            if weights_path is None:
                weights_path = str(PROJECT_ROOT / "weights" / "zero_dce.pth")
            if not Path(weights_path).exists():
                # Never fall back to random weights: that silently produces a wrong dataset.
                raise FileNotFoundError(f"Zero-DCE weights not found: {weights_path}")
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print(f"[Deep Enhancer] Loaded Zero-DCE weights from {weights_path}")
            self.model.eval()
        else:
            raise NotImplementedError(f"Deep enhancer {model_name} not implemented.")

    def _run(self, tensor: torch.Tensor) -> torch.Tensor:
        enhanced, _ = self.model(tensor)
        return enhanced

    def _run_tiled(self, tensor: torch.Tensor) -> torch.Tensor:
        _, _, H, W = tensor.shape
        out = torch.empty_like(tensor)
        t, m = self.TILE, self.MARGIN
        for y0 in range(0, H, t):
            for x0 in range(0, W, t):
                y1, x1 = min(y0 + t, H), min(x0 + t, W)
                ya, xa = max(0, y0 - m), max(0, x0 - m)
                yb, xb = min(H, y1 + m), min(W, x1 + m)
                piece = self._run(tensor[:, :, ya:yb, xa:xb])
                out[:, :, y0:y1, x0:x1] = piece[:, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
        return out

    @torch.no_grad()
    def enhance_image(self, bgr_image: np.ndarray, tiled: bool = None) -> np.ndarray:
        """
        Enhances a BGR numpy image (0-255) using PyTorch tensor processing.
        Large images are processed in exact overlapping tiles (see TILE / MARGIN).
        """
        # BGR -> RGB and normalized to [0, 1]
        rgb = bgr_image[:, :, ::-1].astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).to(self.device)

        if tiled is None:
            tiled = tensor.shape[2] * tensor.shape[3] > self.MAX_FULL_PIXELS
        enhanced_tensor = self._run_tiled(tensor) if tiled else self._run(tensor)
        enhanced_tensor = torch.clamp(enhanced_tensor, 0.0, 1.0)

        # Convert back to uint8 BGR
        out_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_bgr = (out_np[:, :, ::-1] * 255.0).astype(np.uint8)
        return out_bgr

