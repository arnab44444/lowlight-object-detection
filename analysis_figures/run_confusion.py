"""
Confusion matrix of RT-DETR-L (D) on the ExDark test split at the usual operating confidence (0.25).
(The matrices from run_test_curves.py use conf 0.001, which is right for mAP but floods a confusion matrix with
low-confidence boxes.) Output: analysis_figures/data/cm_D_conf025.npz

    python analysis_figures/run_confusion.py [--device cpu] [--model D]
"""
import argparse
from pathlib import Path

import numpy as np
from ultralytics import RTDETR, YOLO

R = Path(__file__).resolve().parents[1]
MODELS = {"A": (YOLO, "runs/train/yolov8n_raw_baseline-2/weights/best.pt"),
          "D": (RTDETR, "runs/train/rtdetr_raw_experiment/weights/best.pt")}
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--model", default="D")
a = ap.parse_args()
cls, w = MODELS[a.model]
v = cls(str(R / w)).val(data=str(R / "data/processed/yolo_format/data.yaml"), split="test", imgsz=640, batch=8,
                        conf=0.25, iou=0.7, device=a.device, plots=True, verbose=False,
                        project=str(R / "analysis_figures"), name=f"val_cm_{a.model}", exist_ok=True)
np.savez(R / f"analysis_figures/data/cm_{a.model}_conf025.npz", cm=v.confusion_matrix.matrix,
         names=np.array(list(v.names.values())))
print("saved", a.model, v.confusion_matrix.matrix.shape, flush=True)
