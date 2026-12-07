"""
Test-split precision-recall curves and confusion matrices for A (YOLOv8n), E (YOLO11x) and D (RT-DETR-L).
Same protocol as the benchmark (conf 0.001, NMS IoU 0.7, imgsz 640). CPU by default (GPU shared with other jobs).
Saves curve data to analysis_figures/data/<id>.npz and Ultralytics' own plots to analysis_figures/val_<id>/.

    python analysis_figures/run_test_curves.py [--device cpu]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import RTDETR, YOLO

R = Path(__file__).resolve().parents[1]
OUT = R / "analysis_figures"
DATA = R / "data/processed/yolo_format/data.yaml"
MODELS = {"A": (YOLO, "runs/train/yolov8n_raw_baseline-2/weights/best.pt"),
          "E": (YOLO, "runs/train/yolo11x_lowlight_aug-2/weights/best.pt"),
          "D": (RTDETR, "runs/train/rtdetr_raw_experiment/weights/best.pt")}

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
(OUT / "data").mkdir(parents=True, exist_ok=True)
for eid, (cls, w) in MODELS.items():
    f = OUT / "data" / f"{eid}.npz"
    if f.exists():
        print(eid, "cached")
        continue
    v = cls(str(R / w)).val(data=str(DATA), split="test", imgsz=640, batch=8, conf=0.001, iou=0.7, device=a.device,
                            plots=True, verbose=False, project=str(OUT), name=f"val_{eid}", exist_ok=True)
    curves = {n: c for c, n in zip(v.curves_results, v.curves)}
    print(eid, "curves:", list(curves), flush=True)
    key = next(n for n in curves if n.lower().startswith("precision-recall"))
    px, prec = np.asarray(curves[key][0]), np.asarray(curves[key][1])
    cm = v.confusion_matrix.matrix
    np.savez(f, px=px, pr=prec, cm=cm, names=np.array(list(v.names.values())),
             map50=v.box.map50, map=v.box.map, ap50=v.box.ap50)
    print(eid, json.dumps({"map50": float(v.box.map50), "map50_95": float(v.box.map)}), flush=True)
print("done")
