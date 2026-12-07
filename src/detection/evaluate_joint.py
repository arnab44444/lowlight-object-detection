"""
Joint Zero-DCE + YOLOv8n Test Evaluation and Latency Benchmarker.
Measures:
- Detection Metrics: mAP@50, mAP@50:95, Precision, Recall, F1
- Computational Metrics: Latency (ms), FPS, Peak VRAM (MB) on a dummy input.
  For thesis numbers use src/evaluation/run_test_benchmark.py (real frames, same harness for all).
"""

import os
import sys
import time
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import numpy as np

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect import DetectionValidator

from src.enhancement.deep_enhancers import DCENet
from src.detection.joint_train import JointZeroDCEYOLO


def evaluate_joint_model(
    joint_weights: str = "runs/train/joint_zerodce_yolov8n/weights/best.pt",
    detector_base_weights: str = "runs/train/yolov8n_raw_baseline-2/weights/best.pt",
    data_yaml: str = "data/processed/yolo_format/data.yaml",
    split: str = "test",
    img_size: int = 640,
    device: str = "cuda:0",
    warmup_runs: int = 30,
    bench_runs: int = 100
):
    print("=" * 70)
    print("Evaluating Task-Driven Joint Fine-Tuned Model (Exp L)")
    print(f"Weights: {joint_weights} | Split: {split} | Device: {device}")
    print("=" * 70)

    # 1. Rebuild joint model architecture
    dce = DCENet().to(device)
    yolo_base = YOLO(detector_base_weights)
    det_model = yolo_base.model.to(device)
    det_model.args = get_cfg()

    joint_model = JointZeroDCEYOLO(dce, det_model).to(device)

    # Load joint trained state dict
    state_dict = torch.load(joint_weights, map_location=device)
    joint_model.load_state_dict(state_dict)
    joint_model.eval()

    # 2. Benchmark End-to-End Latency and Memory
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    dummy_input = torch.rand(1, 3, img_size, img_size, device=device)

    # Warmup
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = joint_model(dummy_input)
    torch.cuda.synchronize()

    # Timing
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = []
    with torch.no_grad():
        for _ in range(bench_runs):
            starter.record()
            _ = joint_model(dummy_input)
            ender.record()
            torch.cuda.synchronize()
            timings.append(starter.elapsed_time(ender))

    avg_latency = float(np.mean(timings))
    std_latency = float(np.std(timings))
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

    print(f"[Profiling] End-to-End Latency: {avg_latency:.2f} \u00b1 {std_latency:.2f} ms | FPS: {fps:.1f} | Peak VRAM: {peak_vram:.1f} MB")

    # 3. Detection Validation
    val_args = get_cfg()
    val_args.data = data_yaml
    val_args.split = split
    val_args.batch = 16
    val_args.imgsz = img_size
    val_args.device = 0
    val_args.save = True
    val_args.plots = True
    val_args.project = "runs/val"
    val_args.name = "joint_zerodce_yolov8n_test"

    validator = DetectionValidator(args=val_args)
    validator(model=joint_model)

    map50 = float(validator.metrics.box.map50)
    map50_95 = float(validator.metrics.box.map)
    precision = float(validator.metrics.box.mp)
    recall = float(validator.metrics.box.mr)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)


    results = {
        "model": "Joint Zero-DCE + YOLOv8n (Exp L)",
        "enhancement": "Task-Driven Joint Fine-Tuning",
        "detector": "YOLOv8n",
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": map50,
        "map50_95": map50_95,
        "latency_ms": avg_latency,
        "fps": fps,
        "peak_vram_mb": peak_vram
    }

    print("=" * 70)
    print("Final Benchmark Results (Joint Zero-DCE + YOLOv8n):")
    print(f"mAP@50: {map50*100:.2f}% | mAP@50:95: {map50_95*100:.2f}%")
    print(f"Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1: {f1*100:.2f}%")
    print(f"Pipeline Latency: {avg_latency:.2f} ms | FPS: {fps:.1f}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="runs/train/joint_zerodce_yolov8n/weights/best.pt")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    evaluate_joint_model(joint_weights=args.weights, split=args.split)

