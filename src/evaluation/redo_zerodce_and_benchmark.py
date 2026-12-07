"""
Rebuilds the Zero-DCE dataset, retrains Exp C, then runs the full test benchmark.

Why: the old data/processed/ExDark_ZERO-DCE images were darker than the raw images
(mean brightness 28.7 vs 33.2 on a test sample) instead of Zero-DCE enhanced
(about 4x brighter with weights/zero_dce.pth). So the old Exp C never tested Zero-DCE.

Steps (each is skipped if already done, so the script can be re-run safely):
  1. move the old dataset to data/processed/ExDark_ZERO-DCE_OLD_darkened
  2. regenerate data/processed/ExDark_ZERO-DCE with weights/zero_dce.pth
  3. verify it: same image counts as yolo_format, pixel-exact match with the enhancer
     on sample images, and brighter than the raw images
  4. train YOLOv8n on it with the same settings as the original Exp A/B/C runs
     -> runs/train/yolov8n_zerodce_fixed
  5. run src/evaluation/run_test_benchmark.py for all experiments

    python -m src.evaluation.redo_zerodce_and_benchmark
"""

import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd

R = PROJECT_ROOT
RAW = R / "data/processed/yolo_format"
DCE_DS = R / "data/processed/ExDark_ZERO-DCE"
OLD_DS = R / "data/processed/ExDark_ZERO-DCE_OLD_darkened"
WEIGHTS = R / "weights/zero_dce.pth"
MARKER = DCE_DS / "_built_with.json"
RUN_NAME = "yolov8n_zerodce_fixed"
RUN_DIR = R / "runs/train" / RUN_NAME
EPOCHS = 15


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def step1_move_old():
    if DCE_DS.exists() and not MARKER.exists():
        if OLD_DS.exists():
            raise RuntimeError(f"{OLD_DS} already exists; refusing to overwrite it.")
        DCE_DS.rename(OLD_DS)
        yml = OLD_DS / "data.yaml"
        if yml.exists():  # keep the old yaml pointing at the old images
            import yaml
            cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
            cfg["path"] = str(OLD_DS).replace("\\", "/")
            yml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        log(f"Moved old (darkened) dataset to {OLD_DS}")
    else:
        log("Step 1: nothing to move")


def step2_build():
    if MARKER.exists():
        log("Step 2: Zero-DCE dataset already rebuilt, skipping")
        return
    from src.enhancement.precompute_enhanced import precompute_enhanced_dataset
    log("Step 2: building Zero-DCE dataset (GPU)")
    precompute_enhanced_dataset(source_dir=str(RAW), output_dir=str(DCE_DS), method="zero-dce", batch_device="cuda")


def step3_verify(device="cuda"):
    from src.detection.evaluate_ensemble import list_images
    from src.enhancement.deep_enhancers import DeepEnhancerWrapper
    log(f"Step 3: verifying {DCE_DS}")
    for split in ("train", "val", "test"):
        n_raw = len(list_images(RAW / "images" / split))
        n_new = len(list_images(DCE_DS / "images" / split))
        n_lbl = len(list(( DCE_DS / "labels" / split).glob("*.txt")))
        if not (n_raw == n_new == n_lbl):
            raise RuntimeError(f"{split}: raw={n_raw} enhanced={n_new} labels={n_lbl}")
        log(f"  {split}: {n_new} images, {n_lbl} labels")

    enh = DeepEnhancerWrapper("zero-dce", weights_path=str(WEIGHTS), device=device)
    test_imgs = list_images(RAW / "images/test")
    sample = random.Random(0).sample(test_imgs, 6)
    for p in sample:
        out = enh.enhance_image(cv2.imread(str(p)))
        if p.suffix.lower() in (".jpg", ".jpeg"):
            out = cv2.imdecode(cv2.imencode(".jpg", out)[1], cv2.IMREAD_COLOR)
        ref = cv2.imread(str(DCE_DS / "images/test" / p.name))
        diff = int(np.abs(out.astype(int) - ref.astype(int)).max())
        if diff > 2:
            raise RuntimeError(f"{p.name}: dataset image differs from enhancer output (max diff {diff})")
    log("  sample images match the enhancer output")

    sample = random.Random(1).sample(test_imgs, 100)
    b_raw = np.mean([cv2.imread(str(p)).mean() for p in sample])
    b_new = np.mean([cv2.imread(str(DCE_DS / "images/test" / p.name)).mean() for p in sample])
    log(f"  mean brightness raw={b_raw:.1f} zero-dce={b_new:.1f}")
    if b_new <= b_raw:
        raise RuntimeError("Zero-DCE dataset is not brighter than raw - something is wrong")

    MARKER.write_text(json.dumps({"weights": str(WEIGHTS), "weights_sha256": sha256(WEIGHTS),
                                  "built": datetime.now().isoformat(timespec="seconds"),
                                  "mean_brightness_raw": b_raw, "mean_brightness_zerodce": b_new}, indent=2))


def _epochs_done():
    csv = RUN_DIR / "results.csv"
    return len(pd.read_csv(csv)) if csv.exists() else 0


def step4_train():
    from ultralytics import YOLO
    done = _epochs_done()
    if done >= EPOCHS and (RUN_DIR / "weights/best.pt").exists():
        log("Step 4: Exp C retrain already finished, skipping")
        return
    if done > 0 and (RUN_DIR / "weights/last.pt").exists():
        log(f"Step 4: resuming Exp C retrain from epoch {done}")
        YOLO(str(RUN_DIR / "weights/last.pt")).train(resume=True)
        return
    if RUN_DIR.exists():
        raise RuntimeError(f"{RUN_DIR} exists but has no usable checkpoint; move it away and re-run.")
    log("Step 4: training YOLOv8n on the rebuilt Zero-DCE dataset (same settings as Exp A/B)")
    YOLO(str(R / "yolov8n.pt")).train(
        data=str(DCE_DS / "data.yaml"), epochs=EPOCHS, batch=16, imgsz=640, device=0, workers=8,
        close_mosaic=10, hsv_v=0.4, seed=0, deterministic=True, optimizer="auto", lr0=0.01,
        project=str(R / "runs/train"), name=RUN_NAME, exist_ok=False)


def step5_benchmark():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()  # leave the GPU to the benchmark process
    log("Step 5: running the full test benchmark")
    subprocess.run([sys.executable, "-m", "src.evaluation.run_test_benchmark"], cwd=str(R), check=True)


if __name__ == "__main__":
    if not WEIGHTS.exists():
        sys.exit(f"Missing {WEIGHTS}")
    step1_move_old()
    step2_build()
    step3_verify()
    step4_train()
    step5_benchmark()
    log("All done.")
