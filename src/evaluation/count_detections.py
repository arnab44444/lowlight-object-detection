"""
Easy-to-read detection counts on the whole test split (complements mAP):
for A (YOLOv8n), E (YOLO11x), D (RT-DETR-L) and F (WBF ensemble of D + E), at the deployment threshold conf >= 0.25,
count correct detections (TP: right class, IoU >= 0.5), false alarms (FP) and missed objects (FN), plus recall by
object size (box area < 1 %, 1-5 %, >= 5 % of the image).

    python -m src.evaluation.count_detections [--device 0]   -> runs/pilots/detection_counts_test.json
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from ultralytics import YOLO

from src.detection.evaluate_ensemble import fuse_pair, list_images, result_to_pred
from src.evaluation.generate_detection_comparison import CONF, WEIGHTS, iou

R = PROJECT_ROOT
OUT = R / "runs/pilots/detection_counts_test.json"


def gt_norm(img_path):
    f = R / "data/processed/yolo_format/labels/test" / f"{img_path.stem}.txt"
    rows = np.loadtxt(f, ndmin=2) if f.exists() and f.stat().st_size else np.zeros((0, 5))
    xc, yc, w, h = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
    boxes = np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1) if len(rows) else np.zeros((0, 4))
    return boxes, rows[:, 0].astype(int), w * h


def match(pb, pc, ps, gb, gc, thr=0.5):
    """Greedy (by score) one-to-one matching; returns TP count and the matched-GT mask. Boxes normalised xyxy."""
    used, tp = np.zeros(len(gb), bool), 0
    for i in np.argsort(-ps):
        cand = np.where((gc == pc[i]) & ~used)[0]
        if len(cand):
            j = cand[np.argmax(iou(pb[i], gb[cand]))]
            if iou(pb[i], gb[j:j + 1])[0] >= thr:
                used[j], tp = True, tp + 1
    return tp, used


def main(device="0"):
    paths = list_images(R / "data/processed/yolo_format/images/test")
    models = {k: YOLO(str(WEIGHTS[k])) for k in ("A", "E", "D")}
    ens = json.loads((R / "runs/benchmark/F_ensemble_detail.json").read_text())["chosen"]
    keys = ("A", "E", "D", "F")
    acc = {k: dict(tp=0, fp=0, fn=0, size_hit={"small": 0, "medium": 0, "large": 0}) for k in keys}
    size_tot = {"small": 0, "medium": 0, "large": 0}
    for i in range(0, len(paths), 16):
        chunk = paths[i:i + 16]
        preds = {k: [result_to_pred(r) for r in m.predict([str(p) for p in chunk], imgsz=640, conf=CONF, device=device,
                                                          verbose=False)] for k, m in models.items()}
        preds["F"] = [fuse_pair(d, e, ens["weights"], ens["iou_thr"], skip_box_thr=0.0, conf_type=ens["conf_type"])
                      for d, e in zip(preds["D"], preds["E"])]
        for n, p in enumerate(chunk):
            gb, gc, area = gt_norm(p)
            bucket = np.where(area < 0.01, "small", np.where(area < 0.05, "medium", "large"))
            for b in bucket:
                size_tot[b] += 1
            for k in keys:
                pr = preds[k][n]
                keep = pr["scores"] >= CONF
                tp, used = match(pr["boxes"][keep], pr["labels"][keep], pr["scores"][keep], gb, gc)
                acc[k]["tp"] += tp
                acc[k]["fp"] += int(keep.sum()) - tp
                acc[k]["fn"] += len(gb) - tp
                for b in bucket[used]:
                    acc[k]["size_hit"][b] += 1
    n_gt = sum(size_tot.values())
    out = {"description": f"Whole test split ({len(paths)} images, {n_gt} objects); conf >= {CONF}; TP = right class and "
                          "IoU >= 0.5 (greedy one-to-one); size buckets by box area fraction (<1 %, 1-5 %, >=5 %)",
           "n_images": len(paths), "n_objects": n_gt, "objects_by_size": size_tot, "models": {}}
    for k in keys:
        a = acc[k]
        out["models"][k] = dict(tp=a["tp"], fp=a["fp"], fn=a["fn"],
                                recall=a["tp"] / n_gt, precision=a["tp"] / max(1, a["tp"] + a["fp"]),
                                recall_by_size={b: a["size_hit"][b] / size_tot[b] for b in size_tot})
    OUT.write_text(json.dumps(out, indent=1))
    for k, v in out["models"].items():
        print(k, {m: (round(x, 3) if isinstance(x, float) else x) for m, x in v.items() if m != "recall_by_size"},
              {b: round(x, 3) for b, x in v["recall_by_size"].items()})
    print("objects by size:", size_tot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    main(ap.parse_args().device)
