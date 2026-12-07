"""
Produces every number in the results table from real runs on the held-out TEST split.
Nothing in this file is a hand-typed result.

What is measured, with identical settings for every experiment:
  accuracy : Ultralytics val on split='test' (imgsz=640, conf=0.001, iou=0.7).
             Exp F (WBF ensemble) is scored with COCO-style mAP (torchmetrics),
             because Ultralytics cannot score fused boxes. Its JSON also holds
             RT-DETR-L and YOLO11x scored the same way, so the gain is like-for-like.
  latency  : wall-clock time per frame on N real test images already in memory
             (enhancement + predict at imgsz=640, conf=0.25, batch 1), after warm-up,
             with CUDA synchronisation. Reported as mean and std, plus peak VRAM.
             Every enhancer (B, C, G) runs on the frame resized to 640 px on the long
             side, the resolution the detector sees. (The old report timed Zero-DCE at
             full image size for C but at 640 for G, which made G look 2x faster.)

Run from the project root once the GPU is free:
    python -m src.evaluation.run_test_benchmark                  # all experiments
    python -m src.evaluation.run_test_benchmark --only A B C     # some experiments
    python -m src.evaluation.run_test_benchmark --skip-latency   # accuracy only
    python -m src.evaluation.run_test_benchmark --max-images 16 --device cpu --out-dir <tmp>   # smoke test

Outputs (default --out-dir runs/benchmark):
    runs/benchmark/<ID>.json        accuracy + latency + settings for each experiment
    runs/benchmark_summary.csv      table built from those files
    pareto_frontier.png             accuracy vs latency plot
"""

import argparse
import gc
import json
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
import yaml
import ultralytics
from ultralytics import YOLO

from src.detection.evaluate_ensemble import (list_images, load_model, result_to_pred, fuse_pair,
                                             run_ensemble_benchmark)
from src.enhancement.traditional import apply_clahe
from src.enhancement.deep_enhancers import DCENet, DeepEnhancerWrapper
from src.evaluation.benchmark_summary import build_summary

R = PROJECT_ROOT
VAL_KW = dict(imgsz=640, batch=16, conf=0.001, iou=0.7, plots=False, verbose=False)
DEPLOY_CONF = 0.25

EXPERIMENTS = {
    "A": dict(name="Raw baseline", detector="YOLOv8n", enhancement="None", kind="single",
              weights="runs/train/yolov8n_raw_baseline-2/weights/best.pt",
              data="data/processed/yolo_format/data.yaml", enhancer=None),
    "B": dict(name="CLAHE + YOLOv8n", detector="YOLOv8n", enhancement="CLAHE", kind="single",
              weights="runs/train/yolov8n_clahe_experiment/weights/best.pt",
              data="data/processed/ExDark_CLAHE/data.yaml", enhancer="clahe"),
    # The old run (yolov8n_zerodce_experiment) was trained on a dataset that was darker than the
    # raw images, not Zero-DCE output. C uses the retrain from redo_zerodce_and_benchmark.py.
    "C": dict(name="Zero-DCE + YOLOv8n", detector="YOLOv8n", enhancement="Zero-DCE (pre-trained; frozen)",
              kind="single", weights="runs/train/yolov8n_zerodce_fixed/weights/best.pt",
              data="data/processed/ExDark_ZERO-DCE/data.yaml", enhancer="zero-dce"),
    "D": dict(name="RT-DETR-L on raw", detector="RT-DETR-L", enhancement="None", kind="single",
              weights="runs/train/rtdetr_raw_experiment/weights/best.pt",
              data="data/processed/yolo_format/data.yaml", enhancer=None),
    "E": dict(name="YOLO11x on raw", detector="YOLO11x", enhancement="None (hsv_v=0.6 aug)", kind="single",
              weights="runs/train/yolo11x_lowlight_aug-2/weights/best.pt",
              data="data/processed/yolo_format/data.yaml", enhancer=None),
    "F": dict(name="WBF ensemble (D + E)", detector="RT-DETR-L + YOLO11x", enhancement="None", kind="ensemble",
              members=("D", "E"), data="data/processed/yolo_format/data.yaml"),
    "G": dict(name="Joint Zero-DCE + YOLOv8n", detector="YOLOv8n", enhancement="Zero-DCE (trained jointly)",
              kind="joint", weights="runs/train/joint_zerodce_yolov8n/weights/best.pt",
              dce_weights="runs/train/joint_zerodce_yolov8n/weights/dce_best.pth",
              det_weights="runs/train/joint_zerodce_yolov8n/weights/det_best.pt",
              base_weights="runs/train/yolov8n_raw_baseline-2/weights/best.pt",
              data="data/processed/yolo_format/data.yaml", enhancer="joint-dce"),
    # G retrained with the standard Ultralytics trainer (src/detection/joint_ultra.py): same settings as A,
    # DCE is the first stage inside the model, so its time is part of latency_ms (enhancement_ms stays ~0).
    "H": dict(name="Joint Zero-DCE + YOLOv8n (Ultralytics trainer)", detector="YOLOv8n",
              enhancement="Zero-DCE (trained jointly; inside model)", kind="single",
              weights="runs/train/joint_dce_yolov8n_ultra/weights/best.pt",
              data="data/processed/yolo_format/data.yaml", enhancer=None),
}


# ----------------------------------------------------------------------------- helpers
def torch_device(device):
    return "cpu" if str(device) == "cpu" else f"cuda:{device}"


def is_cuda(device):
    return str(device) != "cpu" and torch.cuda.is_available()


def sync(device):
    if is_cuda(device):
        torch.cuda.synchronize()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def env_info(device):
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "device": torch.cuda.get_device_name(0) if is_cuda(device) else "cpu",
    }


def subset_yaml(data_yaml, n, work_dir, split="test"):
    """Copies the first n images + labels into work_dir and returns a data.yaml for them (smoke tests only).
    Copying keeps Ultralytics' label cache out of the real data folders."""
    import shutil
    cfg = yaml.safe_load(open(data_yaml, encoding="utf-8"))
    src_root = Path(cfg["path"])
    root = work_dir / "_subset" / Path(data_yaml).parent.name
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for img in list_images(src_root / cfg[split])[:n]:
        shutil.copy2(img, root / "images" / split / img.name)
        lbl = src_root / "labels" / split / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, root / "labels" / split / lbl.name)
    cfg.update(path=str(root).replace("\\", "/"), train=f"images/{split}", val=f"images/{split}",
               test=f"images/{split}")
    out = root / "data.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def test_images_dir(data_yaml):
    cfg = yaml.safe_load(open(data_yaml, encoding="utf-8"))
    return Path(cfg["path"]) / cfg["test"]


def box_metrics(metrics, names):
    box = metrics.box
    per_class = {names[int(c)]: round(float(a), 4) for c, a in zip(metrics.ap_class_index, box.ap50)}
    return {"precision": float(box.mp), "recall": float(box.mr), "map50": float(box.map50),
            "map50_95": float(box.map), "per_class_map50": per_class, "metric": "ultralytics val"}


# ----------------------------------------------------------------------------- accuracy
def eval_single(exp, data_yaml, device, out_dir, eid):
    model = load_model(R / exp["weights"])
    m = model.val(data=str(data_yaml), split="test", device=device, project=str(out_dir / "val_runs"),
                  name=eid, exist_ok=True, **VAL_KW)
    res = box_metrics(m, model.names)
    del model
    free_memory()
    return res


def build_joint(exp, device):
    from ultralytics.cfg import get_cfg
    from src.detection.joint_train import JointZeroDCEYOLO
    td = torch_device(device)
    det = YOLO(str(R / exp["base_weights"])).model.to(td)
    det.args = get_cfg()
    joint = JointZeroDCEYOLO(DCENet().to(td), det).to(td)
    joint.load_state_dict(torch.load(R / exp["weights"], map_location=td))
    return joint.eval()


def eval_joint(exp, data_yaml, device, out_dir, eid):
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect import DetectionValidator
    joint = build_joint(exp, device)
    args = get_cfg(overrides=dict(data=str(data_yaml), split="test", device=device, save=False,
                                  project=str(out_dir / "val_runs"), name=eid, exist_ok=True, **VAL_KW))
    validator = DetectionValidator(args=args)
    validator(model=joint)
    res = box_metrics(validator.metrics, joint.names)
    del joint, validator
    free_memory()
    return res


def eval_ensemble(exp, device, out_dir, max_images):
    d, e = (EXPERIMENTS[k] for k in exp["members"])
    res = run_ensemble_benchmark(rtdetr_weights=R / d["weights"], yolo_weights=R / e["weights"],
                                 data_dir=R / "data/processed/yolo_format", device=device,
                                 max_samples=max_images, out_json=out_dir / "F_ensemble_detail.json")
    t = res["test"]
    return {"precision": None, "recall": None, "map50": t["wbf"]["map50"], "map50_95": t["wbf"]["map50_95"],
            "metric": "COCO-style (torchmetrics) - compare only with same_metric_single_models",
            "same_metric_single_models": {"D_rtdetr": t["rtdetr"], "E_yolo": t["yolo"]},
            "gain_over_rtdetr": res["gain_over_rtdetr"], "wbf": res["chosen"],
            "n_images": res["n_test_images"]}


# ----------------------------------------------------------------------------- latency
def resize_long_side(bgr, size=640):
    """Same scaling Ultralytics' letterbox applies, done before enhancement."""
    h, w = bgr.shape[:2]
    s = size / max(h, w)
    if s == 1:
        return bgr
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR)


def make_enhancer(exp, device):
    """All enhancers run on the frame resized to 640 px (long side), i.e. the resolution the
    detector actually sees, so B, C and G are timed on equal terms."""
    kind = exp.get("enhancer")
    td = torch_device(device)
    if kind is None:
        return None, "-"
    if kind == "clahe":
        fn = apply_clahe
    elif kind == "zero-dce":
        fn = DeepEnhancerWrapper("zero-dce", device=td).enhance_image
    elif kind == "joint-dce":
        fn = DeepEnhancerWrapper("zero-dce", weights_path=str(R / exp["dce_weights"]), device=td).enhance_image
    else:
        raise ValueError(f"unknown enhancer {kind}")
    return (lambda bgr: fn(resize_long_side(bgr))), "640 (long side)"


def make_detector(exp, device, wbf=None):
    """Returns a function frame -> detections and the models to free afterwards."""
    predict_kw = dict(imgsz=640, conf=DEPLOY_CONF, device=device, verbose=False)
    if exp["kind"] == "ensemble":
        d, e = (EXPERIMENTS[k] for k in exp["members"])
        ma, mb = load_model(R / d["weights"]), load_model(R / e["weights"])
        wbf = wbf or {}
        weights, iou = wbf.get("weights", [1.0, 1.0]), wbf.get("iou_thr", 0.7)
        conf_type = wbf.get("conf_type", "max")

        def detect(img):
            # deployment: both models already filter at DEPLOY_CONF, so no extra skip threshold
            pa = result_to_pred(ma.predict(img, **predict_kw)[0])
            pb = result_to_pred(mb.predict(img, **predict_kw)[0])
            return fuse_pair(pa, pb, weights, iou, skip_box_thr=0.0, conf_type=conf_type)

        return detect, [ma, mb]
    if exp["kind"] == "joint":
        model = YOLO(str(R / exp["base_weights"]))
        model.model.load_state_dict(torch.load(R / exp["det_weights"], map_location="cpu"))
    else:
        model = load_model(R / exp["weights"])
    return (lambda img: model.predict(img, **predict_kw)), [model]


def load_frames(n, seed=0):
    paths = list_images(R / "data/processed/yolo_format/images/test")
    paths = random.Random(seed).sample(paths, min(n, len(paths)))
    frames = [cv2.imread(str(p)) for p in paths]
    return [f for f in frames if f is not None]


def measure_latency(exp, device, frames, warmup, wbf=None):
    enhance, enh_res = make_enhancer(exp, device)
    detect, models = make_detector(exp, device, wbf)

    def run(f):
        detect(enhance(f) if enhance else f)

    for f in frames[:warmup]:
        run(f)
    sync(device)
    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats()

    enh_ms, total_ms = [], []
    for f in frames:
        t0 = time.perf_counter()
        x = enhance(f) if enhance else f
        sync(device)
        t1 = time.perf_counter()
        detect(x)
        sync(device)
        t2 = time.perf_counter()
        enh_ms.append((t1 - t0) * 1e3)
        total_ms.append((t2 - t0) * 1e3)

    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if is_cuda(device) else None
    del models, detect, enhance
    free_memory()
    mean = float(np.mean(total_ms))
    return {"latency_ms_mean": mean, "latency_ms_std": float(np.std(total_ms)),
            "enhancement_ms_mean": float(np.mean(enh_ms)), "fps": 1000.0 / mean,
            "peak_vram_mb": peak, "n_frames": len(frames), "warmup": warmup,
            "enhancement_resolution": enh_res, "conf": DEPLOY_CONF, "batch": 1,
            "note": "frames pre-loaded in memory; includes enhancement, pre/post-processing and NMS/WBF"}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Test-split benchmark for all experiments")
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), help="experiment IDs to run")
    ap.add_argument("--device", default="0", help="CUDA index such as 0, or cpu")
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--latency-frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-images", type=int, default=None, help="limit test images (smoke test only)")
    ap.add_argument("--out-dir", default=str(R / "runs/benchmark"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    default_out = out_dir.resolve() == (R / "runs/benchmark").resolve()
    if args.max_images and default_out:
        sys.exit("--max-images gives partial numbers; use it with a separate --out-dir.")

    ids = args.only or list(EXPERIMENTS)
    frames = None
    if not args.skip_latency:
        n = min(args.latency_frames, args.max_images or args.latency_frames)
        frames = load_frames(n)
        print(f"[Latency] {len(frames)} test frames loaded")

    failed = []
    for eid in ids:
        exp = EXPERIMENTS[eid]
        print("\n" + "#" * 70 + f"\n# Exp {eid}: {exp['name']}\n" + "#" * 70)
        needed = [exp[k] for k in ("weights", "dce_weights", "det_weights", "base_weights") if k in exp]
        needed += [EXPERIMENTS[m]["weights"] for m in exp.get("members", ())]
        missing = [p for p in needed if not (R / p).exists()]
        if missing:
            print(f"[skip] missing files: {missing}")
            failed.append(eid)
            continue

        out_file = out_dir / f"{eid}.json"
        record = json.loads(out_file.read_text()) if out_file.exists() else {}
        record.update(id=eid, experiment=exp["name"], detector=exp["detector"],
                      enhancement=exp["enhancement"], split="test")
        data_yaml = R / exp["data"]
        if args.max_images:
            data_yaml = subset_yaml(data_yaml, args.max_images, out_dir)
        try:
            if not args.skip_accuracy:
                if exp["kind"] == "single":
                    acc = eval_single(exp, data_yaml, args.device, out_dir, eid)
                elif exp["kind"] == "joint":
                    acc = eval_joint(exp, data_yaml, args.device, out_dir, eid)
                else:
                    acc = eval_ensemble(exp, args.device, out_dir, args.max_images)
                acc.setdefault("n_images", len(list_images(test_images_dir(R / exp["data"])))
                                if not args.max_images else args.max_images)
                record["accuracy"] = acc
                print(f"[Exp {eid}] test mAP50={acc['map50']*100:.2f}  mAP50-95={acc['map50_95']*100:.2f}")
            if not args.skip_latency:
                wbf = record.get("accuracy", {}).get("wbf")
                record["latency"] = measure_latency(exp, args.device, frames, min(args.warmup, len(frames)), wbf)
                lat = record["latency"]
                print(f"[Exp {eid}] latency {lat['latency_ms_mean']:.2f} ± {lat['latency_ms_std']:.2f} ms "
                      f"({lat['fps']:.1f} FPS)")
            record.pop("error", None)
        except Exception as exc:
            traceback.print_exc()
            record["error"] = repr(exc)
            failed.append(eid)
        record["env"] = env_info(args.device)
        out_file.write_text(json.dumps(record, indent=2))
        free_memory()

    if default_out:
        build_summary(out_dir, R / "runs/benchmark_summary.csv",
                      (R / "pareto_frontier.png", R / "runs/pareto_frontier_comparison.png"))
    else:
        build_summary(out_dir, out_dir / "benchmark_summary.csv", (out_dir / "pareto_frontier.png",))
    if failed:
        print(f"\n[Benchmark] Finished with problems in: {failed}")


if __name__ == "__main__":
    main()
