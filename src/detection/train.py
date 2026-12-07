"""
PyTorch Object Detection Training Engine using Ultralytics Backend.
Supports YOLOv8 (CNN) and RT-DETR (Transformer) architectures.
"""

import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import torch
from ultralytics import YOLO, RTDETR

def train_detector(
    model_type: str = "yolov8n",
    data_yaml: str = None,
    epochs: int = 15,
    batch_size: int = 16,
    img_size: int = 640,
    device: str = "0",
    project: str = None,
    name: str = "experiment",
    close_mosaic: int = 10,
    hsv_v: float = 0.6,
    **kwargs
):
    """
    Trains a detector model (YOLOv8, YOLOv11, or RT-DETR) on the low-light dataset.
    
    Args:
        model_type: 'yolov8n', 'yolo11m', 'yolo11x', or 'rtdetr-l'
        data_yaml: Path to data.yaml
        epochs: Number of training epochs
        batch_size: Batch size
        img_size: Image resolution
        device: CUDA device index (e.g. '0') or 'cpu'
        project: Directory to save run results
        name: Name of this specific run
        close_mosaic: Epochs to disable mosaic for clean unfragmented night scenes
        hsv_v: HSV value (luminance) augmentation factor
    """
    if data_yaml is None:
        data_yaml = str((PROJECT_ROOT / "data" / "processed" / "yolo_format" / "data.yaml").resolve())
    if project is None:
        project = str((PROJECT_ROOT / "runs" / "train").resolve())

    progress_file = PROJECT_ROOT / "training_progress.json"

    print(f"[Detector Engine] Initializing {model_type} on device {device}...")
    if "rtdetr" in model_type.lower():
        model = RTDETR(f"{model_type}.pt")
    else:
        model = YOLO(f"{model_type}.pt")

    # Custom Ultralytics callback to record per-epoch progress
    def on_train_epoch_end(trainer):
        current_epoch = trainer.epoch + 1
        total_epochs = trainer.epochs
        metrics = {
            "current_epoch": current_epoch,
            "total_epochs": total_epochs,
            "train_loss": float(trainer.loss.item()) if hasattr(trainer, "loss") and trainer.loss is not None else 0.0,
            "status": f"Epoch {current_epoch}/{total_epochs} completed"
        }
        with open(progress_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n>>> [EPOCH PROGRESS] {current_epoch}/{total_epochs} Done <<<\n", flush=True)

    model.add_callback("on_train_epoch_end", on_train_epoch_end)

    train_kwargs = {
        "data": data_yaml,
        "epochs": epochs,
        "batch": batch_size,
        "imgsz": img_size,
        "device": device,
        "project": project,
        "name": name,
        "close_mosaic": close_mosaic,
        "hsv_v": hsv_v,
        "workers": kwargs.get("workers", 0),
        "plots": True,
        "save": True,
        "verbose": True
    }
    if kwargs.get("resume", False):
        train_kwargs["resume"] = True

    results = model.train(**train_kwargs)
    print(f"[Detector Engine] Training complete for {name}!")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Object Detection Models on Low-Light Data")
    parser.add_argument("--model", type=str, default="yolov8n", help="Model: yolov8n, yolo11m, yolo11x, rtdetr-l, rtdetr-x")
    parser.add_argument("--data", type=str, default="data/processed/yolo_format/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--name", type=str, default="baseline_raw", help="Experiment name")
    parser.add_argument("--close_mosaic", type=int, default=10, help="Epochs before end to disable mosaic")
    parser.add_argument("--hsv_v", type=float, default=0.6, help="HSV-V luminance augmentation")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (0 recommended on Windows)")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()

    train_detector(
        model_type=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        name=args.name,
        close_mosaic=args.close_mosaic,
        hsv_v=args.hsv_v,
        workers=args.workers,
        resume=args.resume
    )

