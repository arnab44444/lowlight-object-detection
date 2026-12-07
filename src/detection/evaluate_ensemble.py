"""
Weighted Boxes Fusion (WBF) ensemble of RT-DETR-L and a YOLO model.

Evaluation protocol:
  * every image in a split is used (.jpg / .jpeg / .png / .bmp, any letter case);
  * detections are collected at conf=0.001 (as Ultralytics val does), so the
    precision-recall curve is not cut off by a 0.25 display threshold;
  * WBF weights, IoU threshold, score-fusion rule (conf_type) and a minimum box
    score (skip_box_thr) are chosen on the VALIDATION split, and the chosen
    setting is then evaluated once on the TEST split;
  * the two single models and the fused output are scored with the same
    COCO-style metric (torchmetrics + pycocotools), so the gain is like-for-like.

Why conf_type / skip_box_thr are tuned: RT-DETR always returns 300 boxes per image
(one per query), most of them low-score duplicates. WBF also clusters boxes from the
SAME model, and with conf_type="avg" those duplicates drag the fused score of a good
box down, so the ranking is destroyed (on val, WBF of RT-DETR with itself fell from
80.6 to 68.9 mAP50). conf_type="max" or dropping very low scores first avoids this.

Note: these COCO-style numbers are not identical to Ultralytics `model.val()`
numbers (different interpolation), so compare the ensemble with the single
models reported in the same JSON, not with rows measured by Ultralytics.
"""

import sys
import json
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO, RTDETR
from ensemble_boxes import weighted_boxes_fusion
from torchmetrics.detection.mean_ap import MeanAveragePrecision

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_WEIGHT_GRID = ((1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (1.0, 2.0))
DEFAULT_IOU_GRID = (0.55, 0.70, 0.80)
DEFAULT_CONF_TYPE_GRID = ("avg", "max")
DEFAULT_SKIP_GRID = (0.001, 0.05)


def list_images(images_dir):
    """All images in a folder, whatever the extension's letter case."""
    return sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMG_EXTS)


def load_model(weights):
    return RTDETR(str(weights)) if "rtdetr" in str(weights).lower() else YOLO(str(weights))


def _empty_pred(shape):
    return {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32),
            "labels": np.zeros(0, np.int64), "shape": shape}


def result_to_pred(r):
    """Ultralytics Result -> dict with boxes normalised to [0, 1] (xyxy)."""
    h, w = r.orig_shape
    b = r.boxes
    if b is None or len(b) == 0:
        return _empty_pred((h, w))
    xyxy = b.xyxy.cpu().numpy().astype(np.float32)
    xyxy[:, [0, 2]] /= w
    xyxy[:, [1, 3]] /= h
    return {"boxes": np.clip(xyxy, 0.0, 1.0), "scores": b.conf.cpu().numpy().astype(np.float32),
            "labels": b.cls.cpu().numpy().astype(np.int64), "shape": (h, w)}


def collect_predictions(model, img_paths, conf=0.001, max_det=300, imgsz=640, device="0", batch=16, desc=""):
    preds = []
    for i in tqdm(range(0, len(img_paths), batch), desc=desc):
        chunk = [str(p) for p in img_paths[i:i + batch]]
        results = model.predict(source=chunk, imgsz=imgsz, conf=conf, max_det=max_det, device=device, verbose=False)
        preds.extend(result_to_pred(r) for r in results)
    return preds


def load_ground_truth(labels_dir, img_paths, shapes):
    gts = []
    for p, (h, w) in zip(img_paths, shapes):
        f = Path(labels_dir) / f"{p.stem}.txt"
        rows = np.loadtxt(f, ndmin=2) if f.exists() and f.stat().st_size > 0 else np.zeros((0, 5))
        if len(rows):
            xc, yc, bw, bh = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
            boxes = np.stack([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], 1)
        else:
            boxes = np.zeros((0, 4))
        gts.append({"boxes": torch.tensor(boxes, dtype=torch.float32),
                    "labels": torch.tensor(rows[:, 0], dtype=torch.int64)})
    return gts


def score(preds, gts):
    """COCO-style mAP@50 and mAP@50:95 (fractions, 0-1)."""
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    for p, g in zip(preds, gts):
        h, w = p["shape"]
        b = p["boxes"].copy()
        b[:, [0, 2]] *= w
        b[:, [1, 3]] *= h
        metric.update([{"boxes": torch.from_numpy(b), "scores": torch.from_numpy(p["scores"]),
                        "labels": torch.from_numpy(p["labels"])}], [g])
    res = metric.compute()
    return {"map50": float(res["map_50"]), "map50_95": float(res["map"])}


def fuse_pair(pa, pb, weights, iou_thr, skip_box_thr=0.001, conf_type="avg"):
    """WBF for one image given two prediction dicts."""
    if len(pa["boxes"]) + len(pb["boxes"]) == 0:
        return _empty_pred(pa["shape"])
    boxes, scores, labels = weighted_boxes_fusion(
        [pa["boxes"].tolist(), pb["boxes"].tolist()],
        [pa["scores"].tolist(), pb["scores"].tolist()],
        [pa["labels"].tolist(), pb["labels"].tolist()],
        weights=list(weights), iou_thr=iou_thr, skip_box_thr=skip_box_thr, conf_type=conf_type)
    return {"boxes": np.asarray(boxes, np.float32).reshape(-1, 4), "scores": np.asarray(scores, np.float32),
            "labels": np.asarray(labels).astype(np.int64), "shape": pa["shape"]}


def fuse_all(preds_a, preds_b, weights, iou_thr, skip_box_thr=0.001, conf_type="avg"):
    return [fuse_pair(a, b, weights, iou_thr, skip_box_thr, conf_type) for a, b in zip(preds_a, preds_b)]


def _split_data(data_dir, split, max_samples, model_a, model_b, device, names):
    img_paths = list_images(Path(data_dir) / "images" / split)
    if max_samples:
        img_paths = img_paths[:max_samples]
    pa = collect_predictions(model_a, img_paths, device=device, desc=f"{names[0]} [{split}]")
    pb = collect_predictions(model_b, img_paths, device=device, desc=f"{names[1]} [{split}]")
    gts = load_ground_truth(Path(data_dir) / "labels" / split, img_paths, [p["shape"] for p in pa])
    return img_paths, pa, pb, gts


def run_ensemble_benchmark(
    rtdetr_weights="runs/train/rtdetr_raw_experiment/weights/best.pt",
    yolo_weights="runs/train/yolo11x_lowlight_aug-2/weights/best.pt",
    data_dir="data/processed/yolo_format",
    weights=None,
    iou_thr=None,
    weight_grid=DEFAULT_WEIGHT_GRID,
    iou_grid=DEFAULT_IOU_GRID,
    conf_type=None,
    conf_type_grid=DEFAULT_CONF_TYPE_GRID,
    skip_box_thr=None,
    skip_grid=DEFAULT_SKIP_GRID,
    device="0",
    max_samples=None,
    out_json="runs/ensemble_results.json",
    **legacy_kwargs,
):
    """
    Tunes WBF on val (unless weights, iou_thr, conf_type and skip_box_thr are all given), then
    reports RT-DETR alone, YOLO alone and WBF on test. All mAPs are fractions.
    """
    if weights is None and legacy_kwargs.get("weights_list") is not None:
        weights = legacy_kwargs["weights_list"]
    data_dir = Path(data_dir) if Path(data_dir).is_absolute() else PROJECT_ROOT / data_dir
    names = (Path(rtdetr_weights).parent.parent.name, Path(yolo_weights).parent.parent.name)

    print("=" * 70)
    print(f"WBF ensemble: {names[0]} + {names[1]}")
    print("=" * 70)
    model_a, model_b = load_model(rtdetr_weights), load_model(yolo_weights)

    # 1. Choose WBF settings on the validation split
    val_grid = []
    if None not in (weights, iou_thr, conf_type, skip_box_thr):
        chosen = {"weights": list(weights), "iou_thr": float(iou_thr), "conf_type": conf_type,
                  "skip_box_thr": float(skip_box_thr), "chosen_on": "fixed by caller"}
    else:
        w_list = [tuple(weights)] if weights is not None else list(weight_grid)
        i_list = [float(iou_thr)] if iou_thr is not None else list(iou_grid)
        c_list = [conf_type] if conf_type is not None else list(conf_type_grid)
        k_list = [float(skip_box_thr)] if skip_box_thr is not None else list(skip_grid)
        _, va, vb, vg = _split_data(data_dir, "val", max_samples, model_a, model_b, device, names)
        val_single = {"rtdetr": score(va, vg), "yolo": score(vb, vg)}
        print(f"  [val] {names[0]} alone: mAP50={val_single['rtdetr']['map50']*100:.2f} "
              f"mAP50-95={val_single['rtdetr']['map50_95']*100:.2f}")
        for ct, k, w, iou in itertools.product(c_list, k_list, w_list, i_list):
            s = score(fuse_all(va, vb, w, iou, k, ct), vg)
            val_grid.append({"weights": list(w), "iou_thr": iou, "conf_type": ct, "skip_box_thr": k, **s})
            print(f"  [val] conf_type={ct} skip={k} weights={w} iou_thr={iou}: "
                  f"mAP50={s['map50']*100:.2f} mAP50-95={s['map50_95']*100:.2f}", flush=True)
        best = max(val_grid, key=lambda r: (r["map50_95"], r["map50"]))
        chosen = {k: best[k] for k in ("weights", "iou_thr", "conf_type", "skip_box_thr")}
        chosen.update(chosen_on="val (best mAP50-95)", val_single_models=val_single,
                      val_map50=best["map50"], val_map50_95=best["map50_95"])
    print(f"[Ensemble] Using weights={chosen['weights']} iou_thr={chosen['iou_thr']} "
          f"conf_type={chosen['conf_type']} skip_box_thr={chosen['skip_box_thr']} ({chosen['chosen_on']})")

    # 2. Evaluate once on the test split
    test_paths, ta, tb, tg = _split_data(data_dir, "test", max_samples, model_a, model_b, device, names)
    test = {
        "rtdetr": score(ta, tg),
        "yolo": score(tb, tg),
        "wbf": score(fuse_all(ta, tb, chosen["weights"], chosen["iou_thr"], chosen["skip_box_thr"],
                              chosen["conf_type"]), tg),
    }
    del model_a, model_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gain50 = test["wbf"]["map50"] - test["rtdetr"]["map50"]
    gain = test["wbf"]["map50_95"] - test["rtdetr"]["map50_95"]
    print("\n" + "=" * 70)
    print(f"TEST split, {len(test_paths)} images, COCO-style mAP (torchmetrics)")
    print("-" * 70)
    for key, label in (("rtdetr", names[0]), ("yolo", names[1]), ("wbf", "WBF ensemble")):
        print(f"{label:<40} mAP50={test[key]['map50']*100:6.2f}  mAP50-95={test[key]['map50_95']*100:6.2f}")
    print(f"WBF gain over {names[0]}: {gain50*100:+.2f} mAP50 points, {gain*100:+.2f} mAP50-95 points")
    print("=" * 70)

    result = {
        "models": {"rtdetr": str(rtdetr_weights), "yolo": str(yolo_weights)},
        "metric": "COCO-style mAP via torchmetrics/pycocotools (fractions 0-1)",
        "prediction_conf": 0.001,
        "chosen": chosen,
        "val_grid": val_grid,
        "n_test_images": len(test_paths),
        "test": test,
        "gain_over_rtdetr": {"map50": gain50, "map50_95": gain},
    }
    if out_json:
        out = Path(out_json) if Path(out_json).is_absolute() else PROJECT_ROOT / out_json
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"[Ensemble] Saved {out}")
    return result


# Alias kept for the notebook
run_wbf_ensemble = run_ensemble_benchmark

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WBF ensemble: tune on val, report on test")
    parser.add_argument("--rtdetr", default="runs/train/rtdetr_raw_experiment/weights/best.pt")
    parser.add_argument("--yolo", default="runs/train/yolo11x_lowlight_aug-2/weights/best.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit images per split (quick test only)")
    parser.add_argument("--out", default="runs/ensemble_results.json")
    args = parser.parse_args()
    run_ensemble_benchmark(rtdetr_weights=args.rtdetr, yolo_weights=args.yolo, device=args.device,
                           max_samples=args.max_samples, out_json=args.out)
