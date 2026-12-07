"""
Task-Driven Joint Fine-Tuning Module (Exp L)
Jointly optimizes Zero-DCE (Deep Curve Estimation) and YOLOv8n end-to-end.
Backpropagates detection loss (v8DetectionLoss) directly through DCENet curve estimation parameters.
"""

import os
import sys
import time
import json
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import numpy as np

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset, build_dataloader
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.loss import v8DetectionLoss

from src.enhancement.deep_enhancers import DCENet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


class JointZeroDCEYOLO(nn.Module):
    """
    Unified end-to-end architecture coupling DCENet and YOLOv8n.
    """
    def __init__(self, dce_net: nn.Module, detector_model: nn.Module):
        super().__init__()
        self.dce = dce_net
        self.detector = detector_model

        # Forward metadata attributes required by Ultralytics validator & loss
        self.stride = detector_model.stride
        self.names = detector_model.names
        self.nc = detector_model.nc
        self.args = detector_model.args
        self.pt_path = getattr(detector_model, "pt_path", "")
        self.task = detector_model.task

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            # Training pass with batch dictionary
            img = x["img"]
            x_enh, A = self.dce(img)
            preds = self.detector._predict_once(x_enh)
            return preds, A, x_enh
        else:
            # Inference / Validation pass (x is normalized [0, 1] tensor)
            x_enh, _ = self.dce(x)
            return self.detector(x_enh, *args, **kwargs)

    def enhance(self, x: torch.Tensor):
        return self.dce(x)


def compute_dce_regularization_loss(A: torch.Tensor, x_enh: torch.Tensor):
    """
    Computes TV smoothness on curve parameter maps A and color constancy on enhanced images.
    """
    tv_h = torch.mean((A[:, :, 1:, :] - A[:, :, :-1, :]) ** 2)
    tv_w = torch.mean((A[:, :, :, 1:] - A[:, :, :, :-1]) ** 2)
    loss_tv = tv_h + tv_w

    # Color constancy loss
    mean_rgb = torch.mean(x_enh, dim=[2, 3], keepdim=True)
    mr, mg, mb = mean_rgb[:, 0, :, :], mean_rgb[:, 1, :, :], mean_rgb[:, 2, :, :]
    loss_col = torch.mean((mr - mg) ** 2 + (mr - mb) ** 2 + (mg - mb) ** 2)

    return loss_tv, loss_col


def train_joint(
    data_yaml: str = "data/processed/yolo_format/data.yaml",
    dce_weights: str = "weights/zero_dce.pth",
    yolo_weights: str = "runs/train/yolov8n_raw_baseline-2/weights/best.pt",
    output_dir: str = "runs/train/joint_zerodce_yolov8n",
    epochs: int = 15,
    batch_size: int = 16,
    imgsz: int = 640,
    lr_dce: float = 1e-4,
    lr_yolo: float = 2e-4,
    lambda_tv: float = 5.0,
    lambda_col: float = 0.5,
    device: str = "cuda:0"
):
    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("Initializing Task-Driven Joint Fine-Tuning (Exp L)")
    logger.info(f"DCE Initial Weights: {dce_weights}")
    logger.info(f"YOLO Initial Weights: {yolo_weights}")
    logger.info(f"Target Device: {device} | Epochs: {epochs} | Batch: {batch_size}")
    logger.info("=" * 70)

    # 1. Initialize DCENet
    dce = DCENet().to(device)
    if Path(dce_weights).exists():
        dce.load_state_dict(torch.load(dce_weights, map_location=device))
        logger.info("[DCENet] Loaded pre-trained curve estimation weights.")
    else:
        logger.warning(f"[DCENet] Weights not found at {dce_weights}, initializing randomly.")

    # 2. Initialize YOLO Detector
    yolo = YOLO(yolo_weights)
    det_model = yolo.model.to(device)
    cfg = get_cfg()
    det_model.args = cfg

    # Enable gradients across both models
    for p in dce.parameters():
        p.requires_grad = True
    for p in det_model.parameters():
        p.requires_grad = True

    # 3. Assemble Joint Module
    joint_model = JointZeroDCEYOLO(dce, det_model).to(device)

    # 4. Criterion & Optimizer
    criterion = v8DetectionLoss(det_model)

    param_groups = [
        {"params": dce.parameters(), "lr": lr_dce, "name": "dce"},
        {"params": det_model.parameters(), "lr": lr_yolo, "name": "detector"}
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler()

    # 5. Build Training DataLoader
    cfg.data = data_yaml
    cfg.batch = batch_size
    cfg.imgsz = imgsz
    train_dataset = build_yolo_dataset(
        cfg,
        "data/processed/yolo_format/images/train",
        batch=batch_size,
        data={"names": {i: name for i, name in enumerate(det_model.names.values())}}
    )
    train_loader = build_dataloader(train_dataset, batch=batch_size, workers=0, shuffle=True)

    # 6. Build Validation Validator
    val_args = get_cfg()
    val_args.data = data_yaml
    val_args.split = "val"
    val_args.batch = batch_size
    val_args.imgsz = imgsz
    val_args.device = 0
    val_args.save = False
    val_args.plots = False
    validator = DetectionValidator(args=val_args)

    logger.info(f"Training dataset size: {len(train_dataset)} | Num batches: {len(train_loader)}")

    best_map50 = 0.0
    history = []

    for epoch in range(1, epochs + 1):
        joint_model.train()
        total_loss_det = 0.0
        total_loss_tv = 0.0
        total_loss_col = 0.0
        total_loss_all = 0.0

        t0 = time.time()
        for i, batch in enumerate(train_loader):
            # Preprocess batch
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            batch["img"] = batch["img"].float() / 255.0

            optimizer.zero_grad()

            with autocast():
                preds, A, x_enh = joint_model(batch)
                loss_det, loss_items = criterion(preds, batch)
                loss_det_sum = loss_det.sum()

                loss_tv, loss_col = compute_dce_regularization_loss(A, x_enh)
                loss_joint = loss_det_sum + (lambda_tv * loss_tv) + (lambda_col * loss_col)

            scaler.scale(loss_joint).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss_det += loss_det_sum.item()
            total_loss_tv += loss_tv.item()
            total_loss_col += loss_col.item()
            total_loss_all += loss_joint.item()

            if (i + 1) % 50 == 0 or (i + 1) == len(train_loader):
                logger.info(
                    f"Epoch [{epoch:02d}/{epochs:02d}] Batch [{i+1:03d}/{len(train_loader):03d}] | "
                    f"Det Loss: {loss_det_sum.item():.3f} | TV: {loss_tv.item():.4f} | "
                    f"Col: {loss_col.item():.4f} | Total: {loss_joint.item():.3f}"
                )

        scheduler.step()
        epoch_time = time.time() - t0

        avg_det = total_loss_det / len(train_loader)
        avg_tv = total_loss_tv / len(train_loader)
        avg_col = total_loss_col / len(train_loader)
        avg_all = total_loss_all / len(train_loader)

        # Validation Pass
        logger.info(f"Validating Epoch {epoch}...")
        joint_model.eval()
        with torch.no_grad():
            validator(model=joint_model)
            val_map50 = validator.metrics.box.map50
            val_map5095 = validator.metrics.box.map
            val_precision = validator.metrics.box.mp
            val_recall = validator.metrics.box.mr

        logger.info(
            f"=== Epoch {epoch:02d}/{epochs:02d} Completed in {epoch_time:.1f}s ===\n"
            f"Train Loss: {avg_all:.4f} (Det: {avg_det:.4f}, TV: {avg_tv:.4f}, Col: {avg_col:.4f})\n"
            f"Val mAP@50: {val_map50:.4f} | Val mAP@50:95: {val_map5095:.4f} | "
            f"Precision: {val_precision:.4f} | Recall: {val_recall:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": avg_all,
            "det_loss": avg_det,
            "tv_loss": avg_tv,
            "col_loss": avg_col,
            "val_map50": val_map50,
            "val_map5095": val_map5095,
            "val_precision": val_precision,
            "val_recall": val_recall,
            "time_sec": epoch_time
        })

        # Checkpoint saving
        torch.save(joint_model.state_dict(), weights_dir / "last.pt")
        torch.save(dce.state_dict(), weights_dir / "dce_last.pth")
        torch.save(det_model.state_dict(), weights_dir / "det_last.pt")

        if val_map50 > best_map50:
            best_map50 = val_map50
            torch.save(joint_model.state_dict(), weights_dir / "best.pt")
            torch.save(dce.state_dict(), weights_dir / "dce_best.pth")
            torch.save(det_model.state_dict(), weights_dir / "det_best.pt")
            logger.info(f"--> Saved NEW BEST checkpoint (mAP@50: {best_map50:.4f}) at {weights_dir / 'best.pt'}")

    # Save training history
    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info("=" * 70)
    logger.info(f"Task-Driven Joint Training Complete! Best Val mAP@50: {best_map50:.4f}")
    logger.info("=" * 70)
    return best_map50, history


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Task-Driven Joint Fine-Tuning")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--output", type=str, default="runs/train/joint_zerodce_yolov8n")
    args = parser.parse_args()

    train_joint(epochs=args.epochs, batch_size=args.batch, output_dir=args.output)

