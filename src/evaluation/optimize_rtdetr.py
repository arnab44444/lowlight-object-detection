"""
Optimisation of the proposed model (Exp D, RT-DETR-L): before vs after, measured with one protocol.

  1. threshold  - confidence threshold chosen on VALIDATION (max F1); test P/R/F1 and FP at 0.25 vs chosen.
  2. fp16       - half-precision inference: latency and test mAP, FP32 vs FP16.
  3. imgsz      - inference resolution 640 / 800 / 960 (no retraining): test mAP, small-object recall, latency;
                  the size with the best VALIDATION mAP50-95 is marked as the choice.
  4. train30    - retrain RT-DETR-L for 30 epochs with a cosine learning-rate schedule (otherwise identical to D),
                  then test mAP, latency and the validation-chosen threshold again.

Rules: settings are chosen on the validation split only; the test split is only used to report. The "before"
numbers are re-measured here with the same code, so before/after are directly comparable.
Every step is cached in runs/optimize_D/<step>.json and skipped when done; before every GPU step the script waits
until no other (non-IDE) python job runs and the GPU is idle.

    python -m src.evaluation.optimize_rtdetr                 # all steps
    python -m src.evaluation.optimize_rtdetr --steps threshold fp16
"""

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.detection.evaluate_ensemble import list_images, result_to_pred
from src.evaluation.count_detections import match

R = PROJECT_ROOT
OUT = R / "runs/optimize_D"
BASE_W = R / "runs/train/rtdetr_raw_experiment/weights/best.pt"
RUN30 = R / "runs/train/rtdetr_l_30ep_cos"
DATA = R / "data/processed/yolo_format/data.yaml"
DEPLOY_CONF = 0.25
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
SIZES = (640, 800, 960)
IDE_OR_MINE = ("ipykernel_launcher", ".vscode\\extensions", "optimize_rtdetr")
# identical to runs/train/rtdetr_raw_experiment/args.yaml except epochs, cos_lr and workers (8 -> 4: host RAM ran out;
# workers only change data-loading parallelism)
TRAIN_KW = dict(epochs=30, cos_lr=True, batch=8, imgsz=640, device=0, workers=4, close_mosaic=10, hsv_v=0.4, seed=0,
                deterministic=True, optimizer="auto", lr0=0.01, plots=False)


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "status.txt").write_text(line + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- wait for a free machine
def wait_until_free(step):
    ps = "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object { $_.CommandLine }"
    idle = 0
    while idle < 3:
        try:
            out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                                 timeout=120).stdout
            others = [l.strip()[:80] for l in out.splitlines() if l.strip() and not any(k in l for k in IDE_OR_MINE)]
        except Exception:
            others = ["<check failed>"]
        try:
            u, m = map(int, subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                           timeout=60).stdout.strip().split(","))
        except Exception:
            u, m = 100, 99999
        idle = idle + 1 if (not others and u < 20 and m < 3000) else 0
        log(f"before {step}: waiting (other jobs={len(others)} {others[0] if others else ''} gpu={u}% mem={m}MB "
            f"idle={idle}/3)")
        if idle < 3:
            time.sleep(120)


# ----------------------------------------------------------------------------- shared measurement code
def load_model(w):
    from ultralytics import RTDETR
    return RTDETR(str(w))


def ground_truth(split, paths):
    gts = []
    for p in paths:
        f = R / "data/processed/yolo_format/labels" / split / f"{p.stem}.txt"
        rows = np.loadtxt(f, ndmin=2) if f.exists() and f.stat().st_size else np.zeros((0, 5))
        xc, yc, w, h = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
        boxes = np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1) if len(rows) else np.zeros((0, 4))
        gts.append((boxes, rows[:, 0].astype(int), w * h))
    return gts


def predict_split(model, split, imgsz=640, half=False, conf=0.001):
    paths = list_images(R / "data/processed/yolo_format/images" / split)
    preds = []
    for i in range(0, len(paths), 16):
        res = model.predict([str(p) for p in paths[i:i + 16]], imgsz=imgsz, conf=conf, half=half, device=0,
                            verbose=False, max_det=300)
        preds.extend(result_to_pred(r) for r in res)
    return preds, ground_truth(split, paths)


def counts(preds, gts, thr):
    """TP/FP/FN at confidence >= thr (IoU >= 0.5, right class) and recall by object size."""
    tp = fp = fn = 0
    hit, tot = {"small": 0, "medium": 0, "large": 0}, {"small": 0, "medium": 0, "large": 0}
    for p, (gb, gc, area) in zip(preds, gts):
        keep = p["scores"] >= thr
        t, used = match(p["boxes"][keep], p["labels"][keep], p["scores"][keep], gb, gc)
        tp, fp, fn = tp + t, fp + int(keep.sum()) - t, fn + len(gb) - t
        for a, u in zip(area, used):
            b = "small" if a < 0.01 else ("medium" if a < 0.05 else "large")
            tot[b] += 1
            hit[b] += int(u)
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return dict(threshold=float(thr), tp=tp, fp=fp, fn=fn, precision=prec, recall=rec,
                f1=2 * prec * rec / max(1e-9, prec + rec), recall_by_size={b: hit[b] / max(1, tot[b]) for b in tot})


def ultra_val(model, split, imgsz=640, half=False):
    m = model.val(data=str(DATA), split=split, imgsz=imgsz, batch=16, conf=0.001, iou=0.7, half=half, plots=False,
                  verbose=False, device=0, workers=2, project=str(OUT / "val"), name=f"{split}_{imgsz}_{int(half)}",
                  exist_ok=True)
    return dict(map50=float(m.box.map50), map50_95=float(m.box.map), precision=float(m.box.mp), recall=float(m.box.mr))


def latency(model, imgsz=640, half=False, n=200, warmup=20):
    """Same protocol as run_test_benchmark: 200 pre-loaded test frames (seed 0), batch 1, conf 0.25, CUDA-synced."""
    from src.evaluation.run_test_benchmark import load_frames
    frames = load_frames(n)
    kw = dict(imgsz=imgsz, conf=DEPLOY_CONF, half=half, device=0, verbose=False)
    for f in frames[:warmup]:
        model.predict(f, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for f in frames:
        t0 = time.perf_counter()
        model.predict(f, **kw)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return dict(latency_ms=float(np.mean(ts)), latency_ms_std=float(np.std(ts)), fps=1000 / float(np.mean(ts)),
                peak_vram_mb=torch.cuda.max_memory_allocated() / 2 ** 20)


def cached(name, fn):
    f = OUT / f"{name}.json"
    if f.exists():
        log(f"{name}: already done")
        return json.loads(f.read_text())
    wait_until_free(name)
    log(f"running {name}")
    res = fn()
    f.write_text(json.dumps(res, indent=1))
    log(f"{name}: saved")
    torch.cuda.empty_cache()
    return res


def threshold_study(weights, tag):
    model = load_model(weights)
    pv, gv = predict_split(model, "val")
    val = [counts(pv, gv, t) for t in THRESHOLDS]
    best = max(val, key=lambda r: r["f1"])
    pt, gt = predict_split(model, "test")
    return dict(model=tag, chosen_on="val (max F1)", chosen_threshold=best["threshold"],
                val_curve=[{k: r[k] for k in ("threshold", "precision", "recall", "f1")} for r in val],
                test_at_0_25=counts(pt, gt, DEPLOY_CONF), test_at_chosen=counts(pt, gt, best["threshold"]))


# ----------------------------------------------------------------------------- the four steps
def step_threshold():
    return threshold_study(BASE_W, "D (15 epochs)")


def step_fp16():
    model = load_model(BASE_W)
    return {"fp32": dict(**ultra_val(model, "test", half=False), **latency(model, half=False)),
            "fp16": dict(**ultra_val(model, "test", half=True), **latency(model, half=True))}


def step_imgsz():
    model = load_model(BASE_W)
    out = {}
    for s in SIZES:
        pt, gt = predict_split(model, "test", imgsz=s)
        out[str(s)] = dict(val=ultra_val(model, "val", imgsz=s), test=ultra_val(model, "test", imgsz=s),
                           test_counts_at_0_25=counts(pt, gt, DEPLOY_CONF), **latency(model, imgsz=s))
        torch.cuda.empty_cache()
    out["chosen_on_val"] = max(SIZES, key=lambda s: out[str(s)]["val"]["map50_95"])
    return out


def train30():
    """Train in a child process (fresh CUDA memory); resume if interrupted."""
    csv = RUN30 / "results.csv"
    done = max(0, len(csv.read_text().splitlines()) - 1) if csv.exists() else 0
    if done >= TRAIN_KW["epochs"] and (RUN30 / "weights/best.pt").exists():
        log("train30: already trained")
        return
    wait_until_free("train30")
    log(f"train30: training RT-DETR-L 30 epochs + cosine LR ({done} epochs done so far)")
    code = ("import sys; sys.path.insert(0, r'%s')\nfrom ultralytics import RTDETR\n" % R)
    if done > 0 and (RUN30 / "weights/last.pt").exists():
        code += f"RTDETR(r'{RUN30 / 'weights/last.pt'}').train(resume=True)"
    else:
        code += (f"RTDETR(r'{R / 'rtdetr-l.pt'}').train(data=r'{DATA}', project=r'{RUN30.parent}', name='{RUN30.name}', "
                 f"exist_ok=False, **{TRAIN_KW!r})")
    with open(OUT / "train30.log", "a", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, "-u", "-c", code], cwd=str(R), stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
    if not (RUN30 / "weights/best.pt").exists():
        raise RuntimeError(f"train30 failed (exit {rc}) - see {OUT / 'train30.log'}")


def step_train30_eval():
    model = load_model(RUN30 / "weights/best.pt")
    return dict(test=ultra_val(model, "test"), **latency(model), threshold=threshold_study(RUN30 / "weights/best.pt",
                                                                                         "D30 (30 epochs, cosine)"))


def step_baseline():
    model = load_model(BASE_W)
    return dict(test=ultra_val(model, "test"), **latency(model))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["baseline", "threshold", "fp16", "imgsz", "train30"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if "baseline" in a.steps:
        cached("baseline", step_baseline)
    if "threshold" in a.steps:
        cached("threshold", step_threshold)
    if "fp16" in a.steps:
        cached("fp16", step_fp16)
    if "imgsz" in a.steps:
        cached("imgsz", step_imgsz)
    if "train30" in a.steps:
        train30()
        cached("train30", step_train30_eval)
    log("OPTIMIZATION STUDY DONE")
