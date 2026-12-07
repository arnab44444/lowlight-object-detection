"""
Joint Zero-DCE + YOLOv8n trained with the STANDARD Ultralytics trainer (fixed Exp G).

Why: the old custom loop in joint_train.py has no warmup, no EMA, no gradient clipping and
no close_mosaic. A pilot showed that this loop alone (with the DCE replaced by an identity)
drops the raw YOLOv8n from 69.0 to 56.8 val mAP50 after one epoch, so Exp G measured the
loop, not the joint idea.

Here DCENet is simply the first stage of a DetectionModel:
    image [0,1] RGB -> DCENet (pre-trained weights/zero_dce.pth, trainable) -> YOLOv8n
and everything else (optimizer, warmup, EMA, AMP, augmentation, close_mosaic, validation,
checkpointing) is the normal Ultralytics DetectionTrainer, with exactly the Exp A settings.
So G vs A differs only in the trainable DCE stage.

    python -m src.detection.joint_ultra                 # full run -> runs/train/joint_dce_yolov8n_ultra
    python -m src.detection.joint_ultra --smoke         # tiny CPU check

Checkpoints are normal Ultralytics checkpoints: YOLO("runs/train/.../best.pt").val(...) and
.predict(...) run the DCE automatically (the project root must be on sys.path to unpickle).
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.checkpoint import checkpoint
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

from src.enhancement.deep_enhancers import DCENet

DCE_WEIGHTS = PROJECT_ROOT / "weights" / "zero_dce.pth"
DCE_CHUNK = 4  # images per checkpointed DCE chunk during training (memory only, no effect on results)

# identical to Exp A (runs/train/yolov8n_raw_baseline-2/args.yaml)
EXP_A_SETTINGS = dict(epochs=15, batch=16, imgsz=640, device=0, workers=8, close_mosaic=10, hsv_v=0.4,
                      seed=0, deterministic=True, optimizer="auto", lr0=0.01)


class DCEDetectionModel(DetectionModel):
    """DetectionModel with a Zero-DCE curve-estimation stage in front of the backbone."""

    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)  # builds the detector and computes strides
        self.dce = DCENet()

    def predict(self, x, *args, **kwargs):
        dce = self._modules.get("dce")  # absent while the parent __init__ computes strides
        if dce is not None:
            if self.training and torch.is_grad_enabled():
                # DCENet runs at full input resolution with 32 channels; storing its activations for
                # backprop needs ~6+ GB at batch 16 / 640 px and ran out of memory on a 12 GB GPU.
                # Checkpointing recomputes them during backward, and because DCENet has no BatchNorm
                # (every image is independent) it is done in chunks of DCE_CHUNK images, so only one
                # chunk's activations exist at a time. Gradients are identical to the plain forward.
                x = torch.cat([checkpoint(lambda t: dce(t)[0], c, use_reentrant=False)
                               for c in x.split(DCE_CHUNK)])
            else:
                # validation runs at 2x the training batch (32 images); chunking keeps the full-resolution
                # 32/64-channel DCE tensors small. Output is identical (images are independent).
                x = torch.cat([dce(c)[0] for c in x.split(DCE_CHUNK)])
        return super().predict(x, *args, **kwargs)


class DCEDetectionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DCEDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)  # detector weights (and DCE weights too when resuming our own checkpoint)
        if weights is None or getattr(weights, "dce", None) is None:
            if not DCE_WEIGHTS.exists():
                raise FileNotFoundError(f"Zero-DCE weights not found: {DCE_WEIGHTS}")
            model.dce.load_state_dict(torch.load(DCE_WEIGHTS, map_location="cpu"))
            if verbose and RANK == -1:
                print(f"[joint] DCE stage initialised from {DCE_WEIGHTS}")
        return model


def train(name="joint_dce_yolov8n_ultra", project=PROJECT_ROOT / "runs/train", **overrides):
    args = dict(model=str(PROJECT_ROOT / "yolov8n.pt"),
                data=str(PROJECT_ROOT / "data/processed/yolo_format/data.yaml"),
                project=str(project), name=name, exist_ok=False, **EXP_A_SETTINGS)
    args.update(overrides)
    trainer = DCEDetectionTrainer(overrides=args)
    trainer.train()
    return trainer


def resume(last_pt, workers=None):
    """Continue an interrupted run from its last.pt (optimizer, EMA and epoch are restored).
    `workers` may be lowered to save host RAM; it only changes data-loading parallelism."""
    overrides = dict(model=str(last_pt), resume=str(last_pt))
    if workers is not None:
        overrides["workers"] = workers
    trainer = DCEDetectionTrainer(overrides=overrides)
    trainer.train()
    return trainer


if __name__ == "__main__":
    # Use the classes from the importable module, not from __main__: checkpoints pickle the model class,
    # and "__main__.DCEDetectionModel" could not be loaded by any other script.
    from src.detection.joint_ultra import train, resume  # noqa: F811
    ap = argparse.ArgumentParser(description="Joint Zero-DCE + YOLOv8n with the standard Ultralytics trainer")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check that everything works")
    ap.add_argument("--name", default="joint_dce_yolov8n_ultra")
    ap.add_argument("--project", default=str(PROJECT_ROOT / "runs/train"))
    ap.add_argument("--resume", metavar="LAST_PT", help="continue an interrupted run from this last.pt")
    ap.add_argument("--workers", type=int, default=None, help="dataloader workers when resuming (host RAM)")
    a = ap.parse_args()
    if a.resume:
        resume(a.resume, a.workers)
    elif a.smoke:
        train(name=a.name, project=a.project, epochs=1, batch=2, imgsz=160, device="cpu", workers=0,
              fraction=0.005, close_mosaic=0, plots=False, exist_ok=True)
    else:
        train(name=a.name, project=a.project)
