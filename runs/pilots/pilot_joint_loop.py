"""Pilot P2: is G's drop caused by DCE, or by the custom training loop itself?

Replicates src/detection/joint_train.py exactly (same init = A's best.pt, AdamW lrs, cosine T_max=15,
AMP, regularisers, no EMA/warmup/clipping), but
  --mode identity : DCE replaced by an identity (no enhancement)  -> isolates the loop
  --mode dce      : the original DCE
and runs only the first N epochs of the 15-epoch schedule, validating after every epoch
(and at epoch 0, before any update) with the same DetectionValidator call.
Only change vs the original: workers=4 instead of 0 (speed only).
"""
import argparse, json, sys, time
from pathlib import Path

R = Path(r"E:\ml\lowlight object detection")
sys.path.insert(0, str(R))

import torch, torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset, build_dataloader
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.loss import v8DetectionLoss
from src.enhancement.deep_enhancers import DCENet
from src.detection.joint_train import JointZeroDCEYOLO, compute_dce_regularization_loss


class IdentityDCE(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))  # unused; keeps the optimizer param group valid

    def forward(self, x):
        return x, torch.zeros(x.shape[0], 24, 2, 2, device=x.device, dtype=x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["identity", "dce"], required=True)
    ap.add_argument("--epochs-run", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device, epochs_sched, bs, imgsz = "cuda:0", 15, 16, 640
    torch.manual_seed(0)

    if a.mode == "dce":
        dce = DCENet().to(device)
        dce.load_state_dict(torch.load(R / "weights/zero_dce.pth", map_location=device))
    else:
        dce = IdentityDCE().to(device)
    yolo = YOLO(str(R / "runs/train/yolov8n_raw_baseline-2/weights/best.pt"))
    det = yolo.model.to(device)
    cfg = get_cfg(); det.args = cfg
    for p in list(dce.parameters()) + list(det.parameters()):
        p.requires_grad = True
    joint = JointZeroDCEYOLO(dce, det).to(device)
    crit = v8DetectionLoss(det)
    opt = torch.optim.AdamW([{"params": dce.parameters(), "lr": 1e-4}, {"params": det.parameters(), "lr": 2e-4}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_sched, eta_min=1e-6)
    scaler = GradScaler()

    data_yaml = str(R / "data/processed/yolo_format/data.yaml")
    cfg.data, cfg.batch, cfg.imgsz = data_yaml, bs, imgsz
    ds = build_yolo_dataset(cfg, str(R / "data/processed/yolo_format/images/train"), batch=bs,
                            data={"names": {i: n for i, n in enumerate(det.names.values())}})
    loader = build_dataloader(ds, batch=bs, workers=2, shuffle=True)
    va = get_cfg(); va.data, va.split, va.batch, va.imgsz, va.device, va.save, va.plots = data_yaml, "val", bs, imgsz, 0, False, False
    validator = DetectionValidator(args=va)

    def validate(ep, t):
        joint.eval()
        with torch.no_grad():
            validator(model=joint)
        m = validator.metrics.box
        rec = {"epoch": ep, "val_map50": float(m.map50), "val_map50_95": float(m.map), "epoch_s": t}
        hist.append(rec); (out / "history.json").write_text(json.dumps(hist, indent=1))
        print(f"[{a.mode}] epoch {ep}: val mAP50={m.map50*100:.2f} mAP50-95={m.map*100:.2f} ({t:.0f}s)", flush=True)

    hist = []
    validate(0, 0)
    for ep in range(1, a.epochs_run + 1):
        joint.train(); t0 = time.time()
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            batch["img"] = batch["img"].float() / 255.0
            opt.zero_grad()
            with autocast():
                preds, A, x_enh = joint(batch)
                ld, _ = crit(preds, batch)
                tv, col = compute_dce_regularization_loss(A, x_enh)
                loss = ld.sum() + 5.0 * tv + 0.5 * col
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        validate(ep, time.time() - t0)


if __name__ == "__main__":
    main()
