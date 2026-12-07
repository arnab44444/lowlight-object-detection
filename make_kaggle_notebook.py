"""
Builds kaggle/rtdetr_enhancement_study.ipynb: does image enhancement help RT-DETR-L (the proposed detector)?

Runs on Kaggle (GPU) with the public ExDark images (dataset washingtongold/exdark-dataset). Our exact labels and
train/val/test split (fixed labels, 3,670/1,701/1,991) and the Zero-DCE weights are embedded in the notebook, so the
data is identical to the local experiments. Trains RT-DETR-L with the settings of Exp D on:
  raw | CLAHE (clipLimit 3.0, as used locally) | Zero-DCE (frozen, pre-processed) | joint Zero-DCE + RT-DETR-L
and evaluates every model on the test split (Ultralytics val, conf 0.001, IoU 0.7).

    python make_kaggle_notebook.py
"""
import base64
import io
import lzma
import zipfile
from pathlib import Path

import nbformat as nbf

R = Path(__file__).resolve().parent
OUT = R / "kaggle/rtdetr_enhancement_study.ipynb"


def assets_b64():
    """One lzma-compressed JSON (all label files as text + split lists) + the Zero-DCE weights.
    Packing the 7,362 tiny label files as text instead of a zip keeps the notebook under Kaggle's 1 MB limit."""
    import json
    data = {"labels": {}, "splits": {}}
    for split in ("train", "val", "test"):
        for f in sorted((R / "data/processed/yolo_format/labels" / split).glob("*.txt")):
            data["labels"][f"{split}/{f.name}"] = f.read_text()
        data["splits"][split] = sorted(p.name for p in (R / "data/processed/yolo_format/images" / split).iterdir())
    blob = json.dumps(data, separators=(",", ":")).encode()
    blob = len(blob).to_bytes(8, "little") + blob + (R / "weights/zero_dce.pth").read_bytes()
    return base64.b85encode(lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME)).decode()


CELLS = [
("md", """# Does image enhancement help RT-DETR-L on ExDark?
Same data, labels, split and training settings as the local Exp D. Four runs: **raw**, **CLAHE**, **Zero-DCE (frozen)**,
**joint Zero-DCE + RT-DETR-L**. Results: `/kaggle/working/results.json`, weights: `/kaggle/working/runs/*/weights/best.pt`.
Note: latency is NOT measured here (different GPU); accuracy only."""),
("code", """!pip -q install ultralytics==8.4.150
import torch, ultralytics, sys
print(torch.__version__, ultralytics.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"""),
("code", """# --- embedded assets: our labels, split lists and Zero-DCE weights
import base64, lzma, json
from pathlib import Path
ASSETS = "__ASSETS__"
W = Path('/kaggle/working'); A = W / 'assets'
raw = lzma.decompress(base64.b85decode(ASSETS)); n = int.from_bytes(raw[:8], 'little')
data = json.loads(raw[8:8 + n]); A.mkdir(parents=True, exist_ok=True); (A / 'zero_dce.pth').write_bytes(raw[8 + n:])
for key, text in data['labels'].items():
    f = A / 'labels' / key; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(text)
for split, names in data['splits'].items():
    (A / 'splits').mkdir(exist_ok=True); (A / 'splits' / f'{split}.txt').write_text('\\n'.join(names))
print(sum(1 for _ in (A / 'labels').rglob('*.txt')), 'label files')"""),
("code", """# --- build the YOLO dataset from the public ExDark images (matched by file name)
import os, shutil
CLASSES = ['Bicycle','Boat','Bottle','Bus','Car','Cat','Chair','Cup','Dog','Motorbike','People','Table']
EXT = {'.jpg','.jpeg','.png','.bmp'}
index = {}
for p in Path('/kaggle/input').rglob('*'):
    if p.suffix.lower() in EXT:
        index.setdefault(p.name.lower(), p)
D = W / 'data'
def make_yaml(root):
    (root / 'data.yaml').write_text('path: %s\\ntrain: images/train\\nval: images/val\\ntest: images/test\\nnames:\\n%s' % (
        root, ''.join(f'  {i}: {c}\\n' for i, c in enumerate(CLASSES))))
missing = []
for split in ('train', 'val', 'test'):
    (D / 'raw/images' / split).mkdir(parents=True, exist_ok=True)
    shutil.copytree(A / 'labels' / split, D / 'raw/labels' / split, dirs_exist_ok=True)
    for name in (A / 'splits' / f'{split}.txt').read_text().split('\\n'):
        src = index.get(name.lower())
        if src is None: missing.append(name); continue
        dst = D / 'raw/images' / split / name
        if not dst.exists(): os.symlink(src, dst)
make_yaml(D / 'raw')
print({s: len(list((D / 'raw/images' / s).iterdir())) for s in ('train','val','test')}, 'missing:', len(missing), missing[:5])
assert not missing, 'some images were not found in the input dataset'"""),
("code", """# --- enhanced datasets: CLAHE (clipLimit 3.0, identical to the local dataset) and Zero-DCE (frozen, pre-trained)
import cv2, numpy as np, torch.nn as nn
from tqdm import tqdm

class DCENet(nn.Module):
    def __init__(self, c=32, it=8):
        super().__init__(); self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, c, 3, 1, 1); self.e_conv2 = nn.Conv2d(c, c, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(c, c, 3, 1, 1); self.e_conv4 = nn.Conv2d(c, c, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(2 * c, c, 3, 1, 1); self.e_conv6 = nn.Conv2d(2 * c, c, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(2 * c, 3 * it, 3, 1, 1)
    def forward(self, x):
        x1 = self.relu(self.e_conv1(x)); x2 = self.relu(self.e_conv2(x1)); x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3)); x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1))); xr = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        e = x
        for r in torch.split(xr, 3, dim=1):
            e = e + r * (e ** 2 - e)
        return e, xr

def clahe(bgr):
    l, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge((cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l), a, b)), cv2.COLOR_LAB2BGR)

dce = DCENet().cuda().eval(); dce.load_state_dict(torch.load(A / 'zero_dce.pth', map_location='cuda'))
@torch.no_grad()
def zero_dce(bgr, tile=1024, m=16):
    t = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].astype(np.float32) / 255)).permute(2, 0, 1)[None].cuda()
    _, _, H, Wd = t.shape; out = torch.empty_like(t)
    for y0 in range(0, H, tile):          # exact tiling (receptive field 15x15) -> bounded memory on large images
        for x0 in range(0, Wd, tile):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, Wd); ya, xa = max(0, y0 - m), max(0, x0 - m)
            piece = dce(t[:, :, ya:min(H, y1 + m), xa:min(Wd, x1 + m)])[0]
            out[:, :, y0:y1, x0:x1] = piece[:, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    return (out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)

for name, fn in (('clahe', clahe), ('zerodce', zero_dce)):
    root = D / name
    for split in ('train', 'val', 'test'):
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        shutil.copytree(A / 'labels' / split, root / 'labels' / split, dirs_exist_ok=True)
        for p in tqdm(sorted((D / 'raw/images' / split).iterdir()), desc=f'{name}/{split}'):
            dst = root / 'images' / split / p.name
            if not dst.exists():
                cv2.imwrite(str(dst), fn(cv2.imread(str(p))))
    make_yaml(root)
print('enhanced datasets ready')"""),
("code", """# --- joint Zero-DCE + RT-DETR-L: DCENet is the first stage of the model, trained with the standard RT-DETR trainer
from torch.utils.checkpoint import checkpoint
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.models.rtdetr.train import RTDETRTrainer

class DCERTDETR(RTDETRDetectionModel):
    def __init__(self, cfg='rtdetr-l.yaml', ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        self.dce = DCENet()
    def predict(self, x, *args, **kwargs):
        d = self._modules.get('dce')
        if d is not None:
            if self.training and torch.is_grad_enabled():   # chunked checkpointing: same gradients, low memory
                x = torch.cat([checkpoint(lambda t: d(t)[0], c, use_reentrant=False) for c in x.split(4)])
            else:
                x = torch.cat([d(c)[0] for c in x.split(4)])
        return super().predict(x, *args, **kwargs)

class DCERTDETRTrainer(RTDETRTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DCERTDETR(cfg, nc=self.data['nc'], ch=self.data['channels'], verbose=verbose)
        if weights:
            model.load(weights)
        if weights is None or getattr(weights, 'dce', None) is None:
            model.dce.load_state_dict(torch.load(A / 'zero_dce.pth', map_location='cpu'))
        return model
print('joint model defined')"""),
("code", """# --- training: identical to the local Exp D (runs/train/rtdetr_raw_experiment/args.yaml)
import json, time, traceback
from ultralytics import RTDETR
KW = dict(epochs=15, batch=8, imgsz=640, device=0, workers=4, close_mosaic=10, hsv_v=0.4, seed=0,
          deterministic=True, optimizer='auto', lr0=0.01, plots=False, project=str(W / 'runs'), exist_ok=True)
RUNS = {'raw': 'raw', 'clahe': 'clahe', 'zerodce': 'zerodce', 'joint': 'raw'}   # run -> dataset
times = {}
for run, ds in RUNS.items():
    if (W / 'runs' / run / 'weights/best.pt').exists():
        print(run, 'already trained'); continue
    t0 = time.time()
    try:
        if run == 'joint':
            DCERTDETRTrainer(overrides=dict(model='rtdetr-l.pt', data=str(D / ds / 'data.yaml'), name=run, **KW)).train()
        else:
            RTDETR('rtdetr-l.pt').train(data=str(D / ds / 'data.yaml'), name=run, **KW)
    except Exception:
        traceback.print_exc()
    times[run] = (time.time() - t0) / 3600
    torch.cuda.empty_cache()
    print(run, f'{times[run]:.2f} h')"""),
("code", """# --- evaluation on the test split (same protocol as locally)
results = {}
for run, ds in RUNS.items():
    w = W / 'runs' / run / 'weights/best.pt'
    if not w.exists():
        results[run] = 'not trained'; continue
    m = RTDETR(str(w)).val(data=str(D / ds / 'data.yaml'), split='test', imgsz=640, batch=16, conf=0.001, iou=0.7,
                           plots=False, verbose=False, device=0, project=str(W / 'val'), name=run, exist_ok=True)
    results[run] = dict(dataset=ds, map50=float(m.box.map50), map50_95=float(m.box.map),
                        precision=float(m.box.mp), recall=float(m.box.mr), train_hours=times.get(run))
    print(run, results[run])
(W / 'results.json').write_text(json.dumps(results, indent=1))
for run in ('clahe', 'zerodce', 'joint'):
    if isinstance(results.get(run), dict) and isinstance(results.get('raw'), dict):
        print(f"{run:8s} vs raw: mAP@50 {100*(results[run]['map50']-results['raw']['map50']):+.2f}  "
              f"mAP@50-95 {100*(results[run]['map50_95']-results['raw']['map50_95']):+.2f}")"""),
]


def main():
    nb = nbf.v4.new_notebook()
    a = assets_b64()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src.replace("__ASSETS__", a))
                for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(exist_ok=True)
    nbf.write(nb, OUT)
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.2f} MB, assets {len(a) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
