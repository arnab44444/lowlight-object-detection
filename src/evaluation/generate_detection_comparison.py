"""
Detection visualisations on the first three test images (boxes with conf >= 0.25).

1. detection_comparison.png - enhancement pipelines, each shown on the image it actually sees:
   A raw + YOLOv8n | B CLAHE + YOLOv8n | C Zero-DCE (frozen) + YOLOv8n | H joint Zero-DCE + YOLOv8n (its own DCE output)
2. detection_comparison_detectors.png - detectors on the raw image, next to the ground truth:
   ground truth | A YOLOv8n | E YOLO11x | D RT-DETR-L | F WBF ensemble (D + E, settings chosen on validation)

Each panel is labelled with TP / FP / FN (a prediction is a TP if it has the right class and IoU >= 0.5 with a
not-yet-matched ground-truth box). The counts are also written to runs/pilots/detection_examples.json so the
documents can quote them. Runs on CPU by default.

Fixed in Nov 2026: column C used to show the old darkened dataset, column H used the raw baseline detector, the
requested samples were ignored, and the rows had large empty gaps.

    python -m src.evaluation.generate_detection_comparison [--device cpu]
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from src.detection.evaluate_ensemble import fuse_pair, result_to_pred
from src.enhancement.deep_enhancers import DeepEnhancerWrapper

R = PROJECT_ROOT
SAMPLES = ("2015_00002.png", "2015_00009.jpg", "2015_00010.jpg")  # first three test images, as in the original figure
CONF = 0.25
WEIGHTS = {
    "A": R / "runs/train/yolov8n_raw_baseline-2/weights/best.pt",
    "B": R / "runs/train/yolov8n_clahe_experiment/weights/best.pt",
    "C": R / "runs/train/yolov8n_zerodce_fixed/weights/best.pt",
    "H": R / "runs/train/joint_dce_yolov8n_ultra/weights/best.pt",
    "D": R / "runs/train/rtdetr_raw_experiment/weights/best.pt",
    "E": R / "runs/train/yolo11x_lowlight_aug-2/weights/best.pt",
}
COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
GT_COLOR = (255, 255, 255)
STATS_JSON = R / "runs/pilots/detection_examples.json"


# ----------------------------------------------------------------------------- helpers
def rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def ground_truth(fname, shape):
    h, w = shape[:2]
    f = R / "data/processed/yolo_format/labels/test" / f"{Path(fname).stem}.txt"
    rows = np.loadtxt(f, ndmin=2) if f.exists() and f.stat().st_size else np.zeros((0, 5))
    xc, yc, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    boxes = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1) if len(rows) else np.zeros((0, 4))
    return boxes, rows[:, 0].astype(int)


def from_result(res):
    b = res.boxes
    keep = b.conf.cpu().numpy() >= CONF
    return b.xyxy.cpu().numpy()[keep], b.cls.cpu().numpy().astype(int)[keep], b.conf.cpu().numpy()[keep]


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def tp_fp_fn(pred, gt, thr=0.5):
    pb, pc, ps = pred
    gb, gc = gt
    used, tp = np.zeros(len(gb), bool), 0
    for i in np.argsort(-ps):
        cand = np.where((gc == pc[i]) & ~used)[0]
        if len(cand):
            j = cand[np.argmax(iou(pb[i], gb[cand]))]
            if iou(pb[i], gb[j:j + 1])[0] >= thr:
                used[j], tp = True, tp + 1
    return tp, len(pb) - tp, len(gb) - tp


def draw(img, boxes, classes, confs, names, color=None):
    img = img.copy()
    s = max(1, round(max(img.shape[:2]) / 640))
    for k, (box, c) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = map(int, box)
        col = color or COLORS[int(c) % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 * s)
        label = names[int(c)] if confs is None else f"{names[int(c)]} {confs[k]:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, s)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6 * s)), (x1 + tw + 4 * s, y1), col, -1)
        cv2.putText(img, label, (x1 + 2 * s, max(th, y1 - 4 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (0, 0, 0), s,
                    cv2.LINE_AA)
    return img


def save_grid(rows, titles, output_path, dpi=150, col_w=4.6):
    """rows: list of lists of (image, caption-under-image). Row heights follow each row's image aspect -> no gaps."""
    aspects = [r[0][0].shape[0] / r[0][0].shape[1] for r in rows]
    fig = plt.figure(figsize=(col_w * len(titles), sum(col_w * a + 0.35 for a in aspects) + 0.4), dpi=dpi)
    gs = fig.add_gridspec(len(rows), len(titles), height_ratios=aspects, hspace=0.12, wspace=0.03,
                          left=0.005, right=0.995, top=1 - 0.4 / fig.get_figheight(), bottom=0.02)
    for i, row in enumerate(rows):
        for j, (im, cap) in enumerate(row):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=13, fontweight="bold", pad=6)
            if cap:
                ax.set_xlabel(cap, fontsize=11, labelpad=3)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[Visualizer] Saved {output_path}")


def tag(stats):
    return f"TP {stats[0]} · FP {stats[1]} · FN {stats[2]}"


# ----------------------------------------------------------------------------- figures
def generate_detection_grid(sample_ids=SAMPLES, device="cpu"):
    for k, w in WEIGHTS.items():
        if not w.exists():
            raise FileNotFoundError(f"Exp {k} weights missing: {w}")
    models = {k: YOLO(str(w)) for k, w in WEIGHTS.items()}
    names = models["A"].names
    h_dce = DeepEnhancerWrapper("zero-dce", device=device)  # Exp H's own DCE, to show what its detector sees
    h_dce.model.load_state_dict(models["H"].model.dce.state_dict())
    ens = json.loads((R / "runs/benchmark/F_ensemble_detail.json").read_text())["chosen"]
    kw = dict(conf=CONF, imgsz=640, device=device, verbose=False)
    stats, rows_enh, rows_det = {}, [], []

    for fname in sample_ids:
        raw_p = R / "data/processed/yolo_format/images/test" / fname
        clahe_p = R / "data/processed/ExDark_CLAHE/images/test" / fname
        dce_p = R / "data/processed/ExDark_ZERO-DCE/images/test" / fname
        raw = rgb(raw_p)
        gt = ground_truth(fname, raw.shape)
        preds = {
            "A": from_result(models["A"](str(raw_p), **kw)[0]),
            "B": from_result(models["B"](str(clahe_p), **kw)[0]),
            "C": from_result(models["C"](str(dce_p), **kw)[0]),
            "H": from_result(models["H"](str(raw_p), **kw)[0]),
            "D": from_result(models["D"](str(raw_p), **kw)[0]),
            "E": from_result(models["E"](str(raw_p), **kw)[0]),
        }
        # F: the deployed ensemble - both detectors at conf 0.25, fused with the validation-chosen WBF settings
        pd_, pe_ = (result_to_pred(models[k](str(raw_p), **kw)[0]) for k in ("D", "E"))
        fz = fuse_pair(pd_, pe_, ens["weights"], ens["iou_thr"], skip_box_thr=0.0, conf_type=ens["conf_type"])
        h, w = raw.shape[:2]
        fb = fz["boxes"] * np.array([w, h, w, h])
        keep = fz["scores"] >= CONF
        preds["F"] = (fb[keep], fz["labels"][keep], fz["scores"][keep])
        s = {k: tp_fp_fn(v, gt) for k, v in preds.items()}
        stats[fname] = {"gt_objects": int(len(gt[0])), **{k: dict(zip(("tp", "fp", "fn"), map(int, v))) for k, v in s.items()}}

        h_view = cv2.cvtColor(h_dce.enhance_image(cv2.imread(str(raw_p))), cv2.COLOR_BGR2RGB)
        rows_enh.append([(draw(raw, *preds["A"], names), tag(s["A"])),
                         (draw(rgb(clahe_p), *preds["B"], names), tag(s["B"])),
                         (draw(rgb(dce_p), *preds["C"], names), tag(s["C"])),
                         (draw(h_view, *preds["H"], names), tag(s["H"]))])
        rows_det.append([(draw(raw, gt[0], gt[1], None, names, color=GT_COLOR), f"{len(gt[0])} objects"),
                         (draw(raw, *preds["A"], names), tag(s["A"])),
                         (draw(raw, *preds["E"], names), tag(s["E"])),
                         (draw(raw, *preds["D"], names), tag(s["D"])),
                         (draw(raw, *preds["F"], names), tag(s["F"]))])

    save_grid(rows_enh, ["A. Raw + YOLOv8n", "B. CLAHE + YOLOv8n", "C. Zero-DCE (frozen) + YOLOv8n",
                         "H. Joint Zero-DCE + YOLOv8n"], R / "detection_comparison.png")
    save_grid(rows_det, ["Ground truth", "A. YOLOv8n", "E. YOLO11x", "D. RT-DETR-L", "F. WBF ensemble (D + E)"],
              R / "detection_comparison_detectors.png")
    totals = {k: {m: sum(stats[f][k][m] for f in stats) for m in ("tp", "fp", "fn")} for k in "ABCHDEF"}
    STATS_JSON.write_text(json.dumps({"description": f"TP/FP/FN at IoU>=0.5, conf>={CONF}, on {list(sample_ids)}",
                                      "per_image": stats, "total": totals,
                                      "gt_total": sum(stats[f]["gt_objects"] for f in stats)}, indent=1))
    print(json.dumps(totals))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    generate_detection_grid(device=a.device)
