"""
Cross-dataset validation on the external datasets: "real" (own photos), "edited" (edited photos, formerly
called "Pinterest & google") and "real+edited" (the user's merged folder).

The datasets only have image-level labels (one class folder per image, no bounding boxes), so box mAP cannot be
computed. Instead the ExDark-trained detectors are evaluated with IMAGE-LEVEL metrics, where the score of class c
for an image is the highest confidence of any box of class c:
  * top1_acc     - the class with the highest score equals the folder label
  * hit@thr      - the folder class is detected with confidence >= thr (0.25 = default, 0.60 = D's val-chosen value)
  * image_mAP    - mean over classes of the average precision of ranking images by the class score (one-vs-rest)
Each metric is reported on the whole dataset and as mean ± std over a stratified 5-fold cross-validation
(seed 0), for each dataset separately.

Models: A (YOLOv8n), E (YOLO11x), D (RT-DETR-L, FP32) and D-opt (RT-DETR-L, FP16 = the optimised proposed model).

Steps (each cached, safe to re-run):
  1. prepare  - extract the zips to data/external/<name>/<Class>/, convert HEIC to JPG (needs `pip install pillow-heif`),
                map folder names to the 12 ExDark classes, find exact duplicates (MD5) within/between the two datasets
                and against ExDark; duplicates of ExDark images are excluded, cross-dataset duplicates are kept once.
  2. predict  - per-image class scores for every model -> runs/external_cv/scores_<model>.npz
  3. evaluate - metrics + 5-fold CV -> runs/external_cv/results.json, summary.csv, per_class.csv

    pip install pillow-heif                      # once, for the iPhone .HEIC photos
    python -m src.evaluation.external_cv         # everything (GPU; waits until no other python job runs)
    python -m src.evaluation.external_cv --limit 10 --device cpu   # quick smoke test
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

R = PROJECT_ROOT
EXT = R / "data/external"
OUT = R / "runs/external_cv"
# name -> zip file or folder with one sub-folder per class ("edited" = the former "Pinterest & google" images)
SOURCES = {"real": R / "real Data.zip", "edited": R / "Edited dataset.zip", "real+edited": R / "real + edited dataset"}
CLASSES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}
MODELS = {  # name: (weights, half precision)
    "A": ("runs/train/yolov8n_raw_baseline-2/weights/best.pt", False),
    "E": ("runs/train/yolo11x_lowlight_aug-2/weights/best.pt", False),
    "D": ("runs/train/rtdetr_raw_experiment/weights/best.pt", False),
    "D-opt": ("runs/train/rtdetr_raw_experiment/weights/best.pt", True),
}
THRESHOLDS = (0.25, 0.60)
K_FOLDS, SEED = 5, 0


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- 1. prepare
def iter_files(src):
    """(relative path, reader) for every file of a zip or a folder."""
    if src.is_dir():
        for p in sorted(src.rglob("*")):
            if p.is_file():
                yield p.relative_to(src.parent).as_posix(), p.read_bytes
    else:
        z = zipfile.ZipFile(src)
        for info in z.infolist():
            if not info.is_dir():
                yield info.filename, (lambda i=info: z.read(i))


def prepare():
    manifest = OUT / "manifest.csv"
    if manifest.exists():
        log("prepare: already done")
        return
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        sys.exit("HEIC photos need the pillow-heif package:  pip install pillow-heif   (then re-run)")
    from PIL import Image

    log("prepare: hashing ExDark images (to detect overlap with ExDark)")
    exdark = {md5(p) for p in (R / "data/processed/yolo_format/images").rglob("*") if p.suffix.lower() in IMG_EXT}
    rows, seen, first_ds = [], {}, {}
    for name, src in SOURCES.items():
        seen = {}  # duplicates are removed WITHIN a dataset; overlap between datasets is only recorded
        for rel, read in iter_files(src):
            parts = rel.split("/")
            if len(parts) < 2 or Path(parts[-1]).suffix.lower() not in IMG_EXT:
                continue
            folder = parts[-2].strip().lower()
            cls = next((c for c in CLASSES if c.lower() == folder), None)
            if cls is None:
                log(f"  skipped (unknown class folder '{parts[-2]}'): {rel}")
                continue
            data = read()
            h = hashlib.md5(data).hexdigest()
            dst = EXT / name / cls / (Path(parts[-1]).stem.strip() + ".jpg")
            k = 1
            while dst.exists():  # same file name in one folder
                dst = EXT / name / cls / f"{Path(parts[-1]).stem.strip()}_{k}.jpg"
                k += 1
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                import io
                Image.open(io.BytesIO(data)).convert("RGB").save(dst, quality=95)
            except Exception as e:
                log(f"  unreadable image skipped: {rel} ({e})")
                continue
            dup_of = seen.get(h)
            seen.setdefault(h, f"{name}:{dst.relative_to(EXT)}")
            other = sorted(d for d in first_ds.get(h, set()) if d != name)
            first_ds.setdefault(h, set()).add(name)
            rows.append(dict(dataset=name, cls=cls, path=str(dst.relative_to(R)), md5=h, source=rel,
                             in_exdark=int(h in exdark), duplicate_of=dup_of or "", also_in="|".join(other)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"prepare: {len(rows)} images; in ExDark: {sum(r['in_exdark'] for r in rows)}; "
        f"exact duplicates: {sum(bool(r['duplicate_of']) for r in rows)}")


def load_manifest(limit=None):
    with open(OUT / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # exclude images that are also in ExDark (would leak training data); keep only the first copy of duplicates
    rows = [r for r in rows if r["in_exdark"] == "0" and not r["duplicate_of"]]
    if limit:
        out = []
        for name in SOURCES:
            out += [r for r in rows if r["dataset"] == name][:limit]
        rows = out
    return rows


# ----------------------------------------------------------------------------- 2. predict
def wait_until_free():
    ps = "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object { $_.CommandLine }"
    idle = 0
    while idle < 2:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
        others = [l for l in out.splitlines() if l.strip() and not any(
            k in l for k in ("ipykernel_launcher", ".vscode\\extensions", "external_cv"))]
        idle = idle + 1 if not others else 0
        if idle < 2:
            log(f"waiting for other python jobs to finish ({len(others)})")
            time.sleep(60)


def predict(rows, device, limit, batch=16, order=None):
    from ultralytics import RTDETR, YOLO
    paths = [str(R / r["path"]) for r in rows]
    for name in order or MODELS:
        w, half = MODELS[name]
        f = OUT / f"scores_{name}{'_limit' if limit else ''}.npz"
        if f.exists() and list(np.load(f)["paths"]) == paths:
            log(f"predict {name}: cached")
            continue
        log(f"predict {name} on {len(paths)} images")
        model = (RTDETR if "rtdetr" in w else YOLO)(str(R / w))
        scores = np.zeros((len(paths), len(CLASSES)), np.float32)
        for i in range(0, len(paths), batch):
            res = model.predict(paths[i:i + batch], imgsz=640, conf=0.001, max_det=300, device=device,
                                half=half and device != "cpu", verbose=False)
            for j, r in enumerate(res):
                for c, s in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                    scores[i + j, c] = max(scores[i + j, c], s)
        np.savez(f, scores=scores, paths=np.array(paths))
        del model


# ----------------------------------------------------------------------------- 3. evaluate
def average_precision(y, s):
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-s)
    y = y[o]
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def metrics(scores, labels):
    out = {"n": int(len(labels)), "top1_acc": float((scores.argmax(1) == labels).mean())}
    for t in THRESHOLDS:
        out[f"hit@{t:.2f}"] = float((scores[np.arange(len(labels)), labels] >= t).mean())
    aps = [average_precision((labels == c).astype(int), scores[:, c]) for c in range(len(CLASSES))]
    out["image_mAP"] = float(np.nanmean(aps))
    return out, aps


def stratified_folds(labels, k=K_FOLDS, seed=SEED):
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(labels), int)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def evaluate(rows, limit, models=None):
    labels_all = np.array([CLASSES.index(r["cls"]) for r in rows])
    ds_all = np.array([r["dataset"] for r in rows])
    # "edited" images that are byte-identical to a "real" photo were not edited: leave them out of "edited"
    unedited = np.array([r["dataset"] == "edited" and "real" in r["also_in"].split("|") for r in rows])
    log(f"edited images identical to a real photo (excluded from 'edited'): {int(unedited.sum())}")
    results, summary, per_class = {}, [], []
    for name in models or MODELS:
        scores = np.load(OUT / f"scores_{name}{'_limit' if limit else ''}.npz")["scores"]
        for ds in SOURCES:
            m = (ds_all == ds) & ~unedited
            s, y = scores[m], labels_all[m]
            full, aps = metrics(s, y)
            folds = stratified_folds(y)
            fold_res = [metrics(s[folds == k], y[folds == k])[0] for k in range(K_FOLDS)]
            cv = {k: (float(np.mean([f[k] for f in fold_res])), float(np.std([f[k] for f in fold_res], ddof=1)))
                  for k in full if k != "n"}
            results[f"{name}|{ds}"] = dict(model=name, dataset=ds, full=full, cv_mean_std=cv, folds=fold_res)
            summary.append(dict(model=name, dataset=ds, n=full["n"],
                                **{k: f"{cv[k][0] * 100:.1f} ± {cv[k][1] * 100:.1f}" for k in cv}))
            per_class.append(dict(model=name, dataset=ds, **{c: (f"{a * 100:.1f}" if a == a else "") for c, a in
                                                             zip(CLASSES, aps)}))
    tag = "_limit" if limit else ""
    (OUT / f"results{tag}.json").write_text(json.dumps(results, indent=1))
    for fname, table in ((f"summary{tag}.csv", summary), (f"per_class{tag}.csv", per_class)):
        with open(OUT / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    log(f"saved {OUT / f'summary{tag}.csv'}")
    for r in summary:
        print("  ", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="models to predict, in this order")
    ap.add_argument("--batch", type=int, default=16, help="images per predict call (lower on CPU)")
    ap.add_argument("--limit", type=int, default=None, help="only N images per dataset (smoke test)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prepare()
    rows = load_manifest(a.limit)
    counts = {n: sum(r["dataset"] == n for r in rows) for n in SOURCES}
    log(f"{len(rows)} images used {counts}")
    if a.device != "cpu":
        wait_until_free()
    predict(rows, a.device, a.limit, a.batch, a.models)
    evaluate(rows, a.limit, [m for m in MODELS if (OUT / f"scores_{m}{'_limit' if a.limit else ''}.npz").exists()])
