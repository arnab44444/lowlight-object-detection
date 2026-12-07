"""
Builds two Kaggle notebooks for the reviewer-driven extra experiments (same data, labels, split and recipe as before):

  kaggle/nb1_yolo11x_and_long_training.ipynb  (~5 h)
      - YOLO11x with exactly the settings of A/D (hsv_v 0.4, close_mosaic 10; batch 8 as for D), seed 0
      - YOLOv8n raw vs frozen Zero-DCE, 50 epochs each, seed 0
  kaggle/nb2_sci_study.ipynb                   (~4 h)
      - SCI (Ma et al., CVPR 2022, official 'medium' weights) enhanced dataset
      - YOLOv8n raw and YOLOv8n + SCI, seeds 0, 1, 2 (same hardware -> paired comparison)
      - RT-DETR-L + SCI, seed 0 (compare with the raw RT-DETR-L run of the first Kaggle notebook)

    python make_kaggle_ablation_notebooks.py
"""
import base64

import nbformat as nbf

from make_kaggle_notebook import CELLS as BASE, R, assets_b64

SCI_B85 = base64.b85encode((R / "weights/sci/medium.pt").read_bytes()).decode()

GPU_CHECK = """import torch
assert torch.cuda.is_available(), 'NO GPU: Session options -> Accelerator -> GPU T4 x2 / P100, then run again'
print(torch.cuda.get_device_name(0))"""

ZERODCE_ONLY = BASE[4][1].replace("for name, fn in (('clahe', clahe), ('zerodce', zero_dce)):",
                                  "for name, fn in (('zerodce', zero_dce),):")
assert ZERODCE_ONLY != BASE[4][1]

TRAIN_EVAL = """# --- train (errors stop the notebook) and evaluate on the test split
import json, time
from ultralytics import YOLO, RTDETR
COMMON = dict(imgsz=640, device=0, workers=4, close_mosaic=10, hsv_v=0.4, deterministic=True, optimizer='auto',
              lr0=0.01, plots=False, project=str(W / 'runs'), exist_ok=True)
results = json.loads((W / RESULTS).read_text()) if (W / RESULTS).exists() else {}
for name, weights, ds, extra in RUNS:
    if name in results:
        print(name, 'done'); continue
    t0 = time.time()
    if not (W / 'runs' / name / 'weights/best.pt').exists():
        cls = RTDETR if 'rtdetr' in weights else YOLO
        cls(weights).train(data=str(D / ds / 'data.yaml'), name=name, **{**COMMON, **extra})
    hours = (time.time() - t0) / 3600
    best = W / 'runs' / name / 'weights/best.pt'
    m = (RTDETR if 'rtdetr' in weights else YOLO)(str(best)).val(
        data=str(D / ds / 'data.yaml'), split='test', imgsz=640, batch=16, conf=0.001, iou=0.7, plots=False,
        verbose=False, device=0, project=str(W / 'val'), name=name, exist_ok=True)
    results[name] = dict(dataset=ds, map50=float(m.box.map50), map50_95=float(m.box.map), precision=float(m.box.mp),
                         recall=float(m.box.mr), train_hours=hours, **{k: v for k, v in extra.items()})
    (W / RESULTS).write_text(json.dumps(results, indent=1))
    print(name, {k: results[name][k] for k in ('map50', 'map50_95', 'train_hours')})
    torch.cuda.empty_cache()
print(json.dumps(results, indent=1))"""

NB1 = [
    ("md", """# Extra experiments 1: YOLO11x with the common recipe, and 50-epoch training
Same data, labels, split as all other runs. Results: `/kaggle/working/results_nb1.json`."""),
    ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3], ("code", ZERODCE_ONLY),
    ("code", "RESULTS = 'results_nb1.json'\n"
             "RUNS = [  # name, weights, dataset, settings that differ from COMMON\n"
             "    ('yolo11x_common', 'yolo11x.pt', 'raw', dict(epochs=15, batch=8, seed=0)),\n"
             "    ('yolov8n_raw_50ep', 'yolov8n.pt', 'raw', dict(epochs=50, batch=16, seed=0)),\n"
             "    ('yolov8n_zerodce_50ep', 'yolov8n.pt', 'zerodce', dict(epochs=50, batch=16, seed=0)),\n"
             "]"),
    ("code", TRAIN_EVAL),
]

SCI_CELL = """# --- SCI enhancement (Ma et al., CVPR 2022; official weights CVPR/weights/medium.pt, github.com/vis-opt-group/SCI)
import cv2, numpy as np, torch.nn as nn, io
from tqdm import tqdm
SCI_B85 = "__SCI__"
class EnhanceNetwork(nn.Module):          # identical to the official model.py (layers=1, channels=3)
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
sci = EnhanceNetwork()
sd = torch.load(io.BytesIO(base64.b85decode(SCI_B85)), map_location='cpu')
sd = {k[len('enhance.'):]: v for k, v in sd.items() if k.startswith('enhance.')}   # official keys: 'enhance.*'
md = sci.state_dict(); assert all(k in sd for k in md), 'SCI weights do not match'
md.update({k: v for k, v in sd.items() if k in md}); sci.load_state_dict(md); sci = sci.cuda().eval()
@torch.no_grad()
def sci_enhance(bgr):                      # official test.py: RGB in [0, 1], output r = clamp(x / illumination)
    x = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].astype(np.float32) / 255)).permute(2, 0, 1)[None].cuda()
    r = torch.clamp(x / sci(x), 0, 1)
    return (r[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)
root = D / 'sci'
for split in ('train', 'val', 'test'):
    (root / 'images' / split).mkdir(parents=True, exist_ok=True)
    shutil.copytree(A / 'labels' / split, root / 'labels' / split, dirs_exist_ok=True)
    for p in tqdm(sorted((D / 'raw/images' / split).iterdir()), desc=f'sci/{split}'):
        dst = root / 'images' / split / p.name
        if not dst.exists():
            cv2.imwrite(str(dst), sci_enhance(cv2.imread(str(p))))
make_yaml(root)
print('SCI dataset ready')"""

NB2 = [
    ("md", """# Extra experiments 2: SCI enhancer
YOLOv8n raw and YOLOv8n + SCI with seeds 0, 1, 2 on the same GPU, and RT-DETR-L + SCI (seed 0).
Results: `/kaggle/working/results_nb2.json`."""),
    ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3], ("code", SCI_CELL),
    ("code", "RESULTS = 'results_nb2.json'\n"
             "RUNS = [(f'yolov8n_{ds}_s{s}', 'yolov8n.pt', ds, dict(epochs=15, batch=16, seed=s))\n"
             "        for s in (0, 1, 2) for ds in ('raw', 'sci')]\n"
             "RUNS.append(('rtdetr_sci_s0', 'rtdetr-l.pt', 'sci', dict(epochs=15, batch=8, seed=0)))"),
    ("code", TRAIN_EVAL),
]


def build(cells, out):
    nb = nbf.v4.new_notebook()
    a = assets_b64()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else
                nbf.v4.new_code_cell(src.replace("__ASSETS__", a).replace("__SCI__", SCI_B85)) for kind, src in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build(NB1, R / "kaggle/nb1_yolo11x_and_long_training.ipynb")
    build(NB2, R / "kaggle/nb2_sci_study.ipynb")
