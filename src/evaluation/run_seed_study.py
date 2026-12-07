"""
Seed study: is "enhancement gives no gain" robust to training randomness?

Trains Exp A (raw), B (CLAHE), C (Zero-DCE, frozen) and H (joint Zero-DCE, Ultralytics trainer) with seeds 1 and 2,
using exactly the settings of the seed-0 runs, then evaluates all 3 seeds x 4 experiments on the test split with the
benchmark protocol (Ultralytics val, imgsz 640, conf 0.001, IoU 0.7) and reports mean ± std and the difference of
each experiment from A with a 95 % confidence interval (Welch t-test).

    python -m src.evaluation.run_seed_study               # train what is missing, then evaluate
    python -m src.evaluation.run_seed_study --eval-only   # only (re)evaluate the finished runs

Every step is skipped when already done and interrupted runs are resumed, so the script can be re-run safely.
Before each training run it waits until no other (non-IDE) python process uses the machine and the GPU is idle,
so it never runs at the same time as other projects' jobs.
Outputs: runs/train/seeds/<ID>_seed<S>/, runs/seeds/results.json, runs/seeds/summary.csv
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

R = PROJECT_ROOT
SEEDS = (0, 1, 2)
EPOCHS = 15
TRAIN_KW = dict(epochs=EPOCHS, batch=16, imgsz=640, device=0, workers=8, close_mosaic=10, hsv_v=0.4,
                deterministic=True, optimizer="auto", lr0=0.01, plots=False)  # = seed-0 runs (args.yaml)
EXPS = {
    "A": dict(name="Raw + YOLOv8n", data="data/processed/yolo_format/data.yaml", joint=False,
              seed0="runs/train/yolov8n_raw_baseline-2"),
    "B": dict(name="CLAHE + YOLOv8n", data="data/processed/ExDark_CLAHE/data.yaml", joint=False,
              seed0="runs/train/yolov8n_clahe_experiment"),
    "C": dict(name="Zero-DCE (frozen) + YOLOv8n", data="data/processed/ExDark_ZERO-DCE/data.yaml", joint=False,
              seed0="runs/train/yolov8n_zerodce_fixed"),
    "H": dict(name="Joint Zero-DCE + YOLOv8n", data="data/processed/yolo_format/data.yaml", joint=True,
              seed0="runs/train/joint_dce_yolov8n_ultra"),
}
OUT = R / "runs/seeds"
STATUS = OUT / "status.txt"
IDE_OR_MINE = ("ipykernel_launcher", ".vscode\\extensions", "run_seed_study")


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(line + "\n", encoding="utf-8")


def run_dir(eid, seed):
    return R / EXPS[eid]["seed0"] if seed == 0 else R / f"runs/train/seeds/{eid}_seed{seed}"


def epochs_done(d):
    f = Path(d) / "results.csv"
    return max(0, len(f.read_text().splitlines()) - 1) if f.exists() else 0


def finished(d):
    return epochs_done(d) >= EPOCHS and (Path(d) / "weights/best.pt").exists()


# ----------------------------------------------------------------------------- waiting for a free machine
def foreign_python():
    ps = "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object { $_.CommandLine }"
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=120).stdout
    except Exception:
        return ["<process check failed>"]
    return [l.strip()[:90] for l in out.splitlines() if l.strip() and not any(k in l for k in IDE_OR_MINE)]


def gpu_state():
    try:
        u, m = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=60).stdout.strip().split(",")
        return int(u), int(m)
    except Exception:
        return 100, 99999


def wait_until_free(step):
    idle = 0
    while idle < 3:  # ~6 minutes of: no other python job, GPU < 20 %, < 3 GB in use
        others, (u, m) = foreign_python(), gpu_state()
        idle = idle + 1 if (not others and u < 20 and m < 3000) else 0
        log(f"before {step}: waiting (other jobs={len(others)} {others[0] if others else ''} gpu={u}% "
            f"mem={m}MB idle={idle}/3)")
        if idle < 3:
            time.sleep(120)


# ----------------------------------------------------------------------------- training (one run per process)
def train_one(eid, seed, workers=None):
    d = run_dir(eid, seed)
    last = d / "weights/last.pt"
    if EXPS[eid]["joint"]:
        from src.detection.joint_ultra import resume, train
        if epochs_done(d) > 0 and last.exists():
            resume(last, workers)
        else:
            kw = dict(TRAIN_KW, seed=seed)
            if workers is not None:
                kw["workers"] = workers
            train(name=d.name, project=d.parent, **kw)
    else:
        from ultralytics import YOLO
        if epochs_done(d) > 0 and last.exists():
            kw = {"resume": True} if workers is None else {"resume": True, "workers": workers}
            YOLO(str(last)).train(**kw)
        else:
            kw = dict(TRAIN_KW, seed=seed)
            if workers is not None:
                kw["workers"] = workers
            YOLO(str(R / "yolov8n.pt")).train(data=str(R / EXPS[eid]["data"]), project=str(d.parent), name=d.name,
                                              exist_ok=False, **kw)


def train_missing():
    jobs = [(e, s) for s in SEEDS[1:] for e in EXPS]  # seed-major order: balanced partial results
    for eid, seed in jobs:
        d = run_dir(eid, seed)
        if finished(d):
            log(f"{eid} seed {seed}: already trained")
            continue
        if d.exists() and not (d / "weights/last.pt").exists():
            raise RuntimeError(f"{d} exists without a checkpoint; move it away and re-run")
        for attempt, workers in enumerate((None, 4, 2)):  # retry with fewer workers if host RAM runs out
            wait_until_free(f"{eid} seed {seed}")
            log(f"training {eid} seed {seed} (attempt {attempt + 1}, workers={workers or TRAIN_KW['workers']})")
            cmd = [sys.executable, "-u", "-m", "src.evaluation.run_seed_study", "--train-one", eid, str(seed)]
            if workers:
                cmd += ["--workers", str(workers)]
            logf = OUT / f"train_{eid}_seed{seed}.log"
            with open(logf, "a", encoding="utf-8") as f:
                rc = subprocess.run(cmd, cwd=str(R), stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
            if finished(d):
                log(f"{eid} seed {seed}: done ({epochs_done(d)} epochs)")
                break
            log(f"{eid} seed {seed}: exit {rc} after {epochs_done(d)} epochs - see {logf.name}")
        else:
            raise RuntimeError(f"{eid} seed {seed} failed 3 times")


# ----------------------------------------------------------------------------- evaluation and statistics
def evaluate():
    from ultralytics import YOLO
    res_f = OUT / "results.json"
    results = json.loads(res_f.read_text()) if res_f.exists() else {}
    for eid in EXPS:
        for seed in SEEDS:
            key = f"{eid}_seed{seed}"
            d = run_dir(eid, seed)
            if not finished(d):
                log(f"{key}: not trained, skipped")
                continue
            w = d / "weights/best.pt"
            if key in results and results[key].get("weights_mtime") == w.stat().st_mtime:
                continue
            log(f"evaluating {key} on test")
            m = YOLO(str(w)).val(data=str(R / EXPS[eid]["data"]), split="test", imgsz=640, batch=16, conf=0.001,
                                 iou=0.7, plots=False, verbose=False, device=0, workers=2,
                                 project=str(OUT / "val"), name=key, exist_ok=True)
            results[key] = dict(exp=eid, seed=seed, weights=str(w.relative_to(R)), weights_mtime=w.stat().st_mtime,
                                precision=float(m.box.mp), recall=float(m.box.mr),
                                map50=float(m.box.map50), map50_95=float(m.box.map))
            res_f.write_text(json.dumps(results, indent=2))
    summarize(results)


def summarize(results):
    import numpy as np
    import pandas as pd
    from scipy import stats
    rows = []
    vals = {e: {k: np.array([r[k] for r in results.values() if r["exp"] == e]) * 100 for k in ("map50", "map50_95")}
            for e in EXPS}
    for eid in EXPS:
        n = len(vals[eid]["map50"])
        if n == 0:
            continue
        row = dict(id=eid, experiment=EXPS[eid]["name"], n_seeds=n)
        for k in ("map50", "map50_95"):
            v = vals[eid][k]
            row[f"{k}_mean"], row[f"{k}_std"] = v.mean(), (v.std(ddof=1) if n > 1 else float("nan"))
            row[f"{k}_seeds"] = " / ".join(f"{x:.2f}" for x in v)
            a = vals["A"][k]
            if eid != "A" and n > 1 and len(a) > 1:
                t = stats.ttest_ind(v, a, equal_var=False)
                ci = t.confidence_interval(0.95)
                row[f"{k}_diff_vs_A"], row[f"{k}_ci95_lo"], row[f"{k}_ci95_hi"], row[f"{k}_p"] = (
                    v.mean() - a.mean(), ci.low, ci.high, t.pvalue)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print(df[[c for c in df.columns if not c.endswith("_seeds")]].to_string(index=False))
    log(f"summary written to {OUT / 'summary.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-one", nargs=2, metavar=("EXP", "SEED"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    if a.train_one:
        train_one(a.train_one[0], int(a.train_one[1]), a.workers)
    else:
        if not a.eval_only:
            train_missing()
            wait_until_free("evaluation")
        evaluate()
        log("SEED STUDY DONE")
