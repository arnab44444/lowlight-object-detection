"""
High-Precision Edge Latency and Computational Footprint Profiler.
Uses CUDA events and memory tracking to profile:
- Enhancement latency (ms)
- Detection inference latency (ms)
- Combined end-to-end latency (ms)
- Pipeline throughput (FPS)
- Peak GPU VRAM allocated (MB)
"""

import time
import torch
import numpy as np
from typing import Optional, Callable
from ultralytics import YOLO, RTDETR

def profile_pipeline(
    detector_model,
    enhancer_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    input_size: tuple = (640, 640),
    num_warmup: int = 20,
    num_runs: int = 100,
    device: str = "cuda"
) -> dict:
    """
    Profiles end-to-end pipeline latency and peak VRAM allocation.
    """
    is_cuda = torch.cuda.is_available() and device.startswith("cuda")
    dummy_frame = np.random.randint(0, 256, (input_size[0], input_size[1], 3), dtype=np.uint8)

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    # Warm-up phase
    for _ in range(num_warmup):
        frame = dummy_frame
        if enhancer_fn is not None:
            frame = enhancer_fn(frame)
        _ = detector_model.predict(source=frame, imgsz=input_size[0], verbose=False, device=device)

    # Benchmark Enhancement Latency
    enhancement_latencies = []
    if enhancer_fn is not None:
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = enhancer_fn(dummy_frame)
            if is_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            enhancement_latencies.append((t1 - t0) * 1000.0)

    # Benchmark Detection Latency
    detection_latencies = []
    test_input = dummy_frame if enhancer_fn is None else enhancer_fn(dummy_frame)
    for _ in range(num_runs):
        if is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            _ = detector_model.predict(source=test_input, imgsz=input_size[0], verbose=False, device=device)
            end_event.record()
            torch.cuda.synchronize()
            detection_latencies.append(start_event.elapsed_time(end_event))
        else:
            t0 = time.perf_counter()
            _ = detector_model.predict(source=test_input, imgsz=input_size[0], verbose=False, device=device)
            t1 = time.perf_counter()
            detection_latencies.append((t1 - t0) * 1000.0)

    mean_enhancement_ms = float(np.mean(enhancement_latencies)) if enhancement_latencies else 0.0
    mean_detection_ms = float(np.mean(detection_latencies))
    total_latency_ms = mean_enhancement_ms + mean_detection_ms
    fps = 1000.0 / total_latency_ms if total_latency_ms > 0 else 0.0

    peak_vram_mb = 0.0
    if is_cuda:
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    profile_results = {
        "enhancement_latency_ms": round(mean_enhancement_ms, 2),
        "detection_latency_ms": round(mean_detection_ms, 2),
        "total_latency_ms": round(total_latency_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_mb": round(peak_vram_mb, 2)
    }

    print(f"[Profiler] Results: Enhancement={profile_results['enhancement_latency_ms']}ms | Detection={profile_results['detection_latency_ms']}ms | Total={profile_results['total_latency_ms']}ms | FPS={profile_results['fps']} | Peak VRAM={profile_results['peak_vram_mb']}MB")
    return profile_results

if __name__ == "__main__":
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"[Profiler] Profiling YOLOv8n baseline on device {device}...")
    model = YOLO("yolov8n.pt")
    profile_pipeline(model, device=device)

