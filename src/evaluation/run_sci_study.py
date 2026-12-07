"""
SCI enhancer study on the local GPU (same hardware as the A/B/C/H seed study).

  1. build data/processed/ExDark_SCI with the official SCI weights (Ma et al., CVPR 2022; CVPR/weights/medium.pt,
     github.com/vis-opt-group/SCI, copied to weights/sci/medium.pt); inference exactly as the official test.py:
     RGB in [0, 1], r = clamp(x / illumination, 0, 1)
  2. train YOLOv8n + SCI with seeds 0, 1, 2 (settings of Exp A) and RT-DETR-L + SCI with seed 0 (settings of Exp D)
  3. evaluate on the test split -> runs/sci/results.json

    python -m src.evaluation.run_sci_study
"""
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

R = Path(__file__).resolve().parents[2]
SRC = R / "data/processed/yolo_format"
DST = R / "data/processed/ExDark_SCI"
OUT = R / "runs/sci"
YOLO_KW = dict(epochs=15, batch=16, imgsz=640, device=0, workers=4, close_mosaic=10, hsv_v=0.4, deterministic=True,
               optimizer="auto", lr0=0.01, plots=False)                       # = Exp A (run_seed_study.TRAIN_KW)
RTDETR_KW = dict(YOLO_KW, batch=8)                                            # = Exp D (args.yaml)
RUNS = [("yolov8n_sci_seed0", "yolov8n.pt", 0), ("yolov8n_sci_seed1", "yolov8n.pt", 1),
        ("yolov8n_sci_seed2", "yolov8n.pt", 2), ("rtdetr_l_sci_seed0", "rtdetr-l.pt", 0)]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


class EnhanceNetwork(nn.Module):  # identical to the official SCI model.py (layers=1, channels=3)
    def __init__(self, layers=1, channels=3):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, channels, 3, 1, 1), nn.ReLU())
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList([self.conv for _ in range(layers)])
        self.out_conv = nn.Sequential(nn.Conv2d(channels, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, x):
        f = self.in_conv(x)
        for c in self.blocks:
            f = f + c(f)
        return torch.clamp(self.out_conv(f) + x, 0.0001, 1)


def wait_until_free():
    ps = "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object { $_.CommandLine }"
    while True:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
        others = [l for l in out.splitlines() if l.strip() and not any(
            k in l for k in ("ipykernel", ".vscode\\extensions", "run_sci_study", "kernel_interrupt"))]
        if not others:
            return
        log(f"waiting for other python jobs ({len(others)})")
        time.sleep(120)


def build_dataset():
    if (DST / "data.yaml").exists():
        log("SCI dataset exists")
        return
    sd = torch.load(R / "weights/sci/medium.pt", map_location="cpu")
    sd = {k[len("enhance."):]: v for k, v in sd.items() if k.startswith("enhance.")}
    net = EnhanceNetwork()
    assert set(net.state_dict()) <= set(sd), "SCI weights do not match"
    net.load_state_dict({k: sd[k] for k in net.state_dict()})
    net = net.cuda().eval()
    for split in ("train", "val", "test"):
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        shutil.copytree(SRC / "labels" / split, DST / "labels" / split, dirs_exist_ok=True)
        files = sorted((SRC / "images" / split).iterdir())
        for i, p in enumerate(files):
            dst = DST / "images" / split / p.name
            if dst.exists():
                continue
            bgr = cv2.imread(str(p))
            x = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].astype(np.float32) / 255)).permute(2, 0, 1)[None]
            with torch.no_grad():
                x = x.cuda()
                r = torch.clamp(x / net(x), 0, 1)
            cv2.imwrite(str(dst), (r[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8))
            if i % 500 == 0:
                log(f"SCI {split}: {i}/{len(files)}")
    (DST / "data.yaml").write_text((SRC / "data.yaml").read_text().replace(
        "data/processed/yolo_format", "data/processed/ExDark_SCI"))
    (DST / "_built_with.json").write_text(json.dumps({"weights": "weights/sci/medium.pt (official SCI, CVPR 2022)",
                                                      "inference": "r = clamp(x / EnhanceNetwork(x), 0, 1), RGB [0,1]"}))
    log("SCI dataset ready")


def main():
    from ultralytics import RTDETR, YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    wait_until_free()
    build_dataset()
    res_f = OUT / "results.json"
    results = json.loads(res_f.read_text()) if res_f.exists() else {}
    data = str(DST / "data.yaml")
    for name, weights, seed in RUNS:
        if name in results:
            log(f"{name}: done")
            continue
        d = R / "runs/train" / name
        cls = RTDETR if "rtdetr" in weights else YOLO
        kw = RTDETR_KW if "rtdetr" in weights else YOLO_KW
        wait_until_free()
        t0 = time.time()
        csv_f = d / "results.csv"
        epochs_done = max(0, len(csv_f.read_text().strip().splitlines()) - 1) if csv_f.exists() else 0
        if (d / "weights/last.pt").exists() and epochs_done < kw["epochs"]:
            log(f"{name}: resuming after epoch {epochs_done}")
            cls(str(d / "weights/last.pt")).train(resume=True, workers=kw["workers"])
        elif not (d / "weights/best.pt").exists():
            cls(str(R / weights)).train(data=data, project=str(d.parent), name=name, exist_ok=False, seed=seed, **kw)
        m = cls(str(d / "weights/best.pt")).val(data=data, split="test", imgsz=640, batch=16, conf=0.001, iou=0.7,
                                                 plots=False, verbose=False, device=0, project=str(OUT / "val"),
                                                 name=name, exist_ok=True)
        results[name] = dict(seed=seed, map50=float(m.box.map50), map50_95=float(m.box.map), precision=float(m.box.mp),
                             recall=float(m.box.mr), train_hours=(time.time() - t0) / 3600,
                             per_class_map50={m.names[i]: float(v) for i, v in enumerate(m.box.ap50)})
        res_f.write_text(json.dumps(results, indent=1))
        log(f"{name}: mAP@50 {results[name]['map50'] * 100:.2f}, mAP@50-95 {results[name]['map50_95'] * 100:.2f}")
        torch.cuda.empty_cache()
    log("all done")


if __name__ == "__main__":
    sys.exit(main())
