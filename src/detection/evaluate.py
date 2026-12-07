"""
Model Evaluation and Benchmark Extraction Engine.
Extracts precision, recall, mAP@50, mAP@50:95 across low-light evaluation splits.
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO, RTDETR

def evaluate_model(
    weights_path: str,
    data_yaml: str = "data/processed/yolo_format/data.yaml",
    split: str = "test",
    img_size: int = 640,
    device: str = "0"
) -> dict:
    """
    Evaluates detector checkpoint on specified split.
    """
    if "rtdetr" in weights_path.lower():
        model = RTDETR(weights_path)
    else:
        model = YOLO(weights_path)

    metrics = model.val(
        data=data_yaml,
        split=split,
        imgsz=img_size,
        device=device,
        verbose=True
    )

    results = {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "f1": float(metrics.box.f1.mean()) if hasattr(metrics.box, "f1") and len(metrics.box.f1) > 0 else 0.0
    }
    print(f"[Evaluation] Metrics: mAP@50={results['map50']:.4f}, mAP@50:95={results['map50_95']:.4f}, Precision={results['precision']:.4f}, Recall={results['recall']:.4f}")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", type=str, default="data/processed/yolo_format/data.yaml")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    evaluate_model(args.weights, data_yaml=args.data, split=args.split)

