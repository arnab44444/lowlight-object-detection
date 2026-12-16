"""
Reviewer-driven revision experiments for the SN Computer Science paper (Kaggle GPU only).
Same labels, recipe and evaluation as all earlier runs.

  kaggle/rev1_official_split_yolo11x50.ipynb   (account 1, ~7.5 h)
      - official ExDark split (imageclasslist.txt; train 2,999 / val 1,800 / test 2,563):
        YOLOv8n raw and frozen Zero-DCE, seeds 0-2; RT-DETR-L raw, seed 0
      - YOLO11x with the common recipe, 50 epochs (our split), seed 0
  kaggle/rev2_cidnet.ipynb                     (account 2, ~3.5 h)
      - HVI-CIDNet (CVPR 2025, Hugging Face weights Fediory/HVI-CIDNet-LOLv1-wperc) as a modern frozen enhancer:
        YOLOv8n raw and HVI-CIDNet, seeds 0-2 (same GPU -> paired); RT-DETR-L + HVI-CIDNet, seed 0
  kaggle/rev3_rtdetr_enh_seeds.ipynb           (account 2, ~8 h)
      - RT-DETR-L + CLAHE / frozen Zero-DCE / frozen SCI, seeds 1 and 2 (seed 0 and raw seeds 0-2 exist)

    python make_kaggle_revision_notebooks.py
"""
import base64
import json
import lzma

from make_kaggle_ablation_notebooks import GPU_CHECK, TRAIN_EVAL, SCI_CELL, SCI_B85, build, BASE, R

OFF = json.loads((R / "kaggle/official_split/official_split_map.json").read_text())
OFF_B85 = base64.b85encode(lzma.compress(json.dumps(OFF, separators=(",", ":")).encode())).decode()

ENH = BASE[4][1]  # CLAHE + Zero-DCE cell (defines DCENet, clahe, zero_dce and builds both datasets)
ZERODCE_ONLY = ENH.replace("for name, fn in (('clahe', clahe), ('zerodce', zero_dce)):",
                           "for name, fn in (('zerodce', zero_dce),):")
assert ZERODCE_ONLY != ENH

OFFICIAL_CELL = """# --- official ExDark split (Groundtruth/imageclasslist.txt of the ExDark authors): same images and labels,
#     only the split assignment changes. 2015_05894 (no boxes) stays excluded -> train 2,999 / val 1,800 / test 2,563
import base64, lzma, json, os
OFF = json.loads(lzma.decompress(base64.b85decode("__OFF__")))
ours = {}
for s in ('train', 'val', 'test'):
    for n in (A / 'splits' / f'{s}.txt').read_text().split('\\n'):
        ours[n] = s
assert set(OFF) == set(ours), 'split map does not match the image list'
def make_official(src, dst):
    for s in ('train', 'val', 'test'):
        (dst / 'images' / s).mkdir(parents=True, exist_ok=True); (dst / 'labels' / s).mkdir(parents=True, exist_ok=True)
    for n, s in OFF.items():
        img = dst / 'images' / s / n
        if not img.exists():
            os.symlink(os.path.realpath(src / 'images' / ours[n] / n), img)
        lab = n.rsplit('.', 1)[0] + '.txt'
        shutil.copy(A / 'labels' / ours[n] / lab, dst / 'labels' / s / lab)
    make_yaml(dst)
    print(dst.name, {s: len(list((dst / 'images' / s).iterdir())) for s in ('train', 'val', 'test')})
make_official(D / 'raw', D / 'official_raw')
make_official(D / 'zerodce', D / 'official_zerodce')"""

CIDNET_CELL = """# --- HVI-CIDNet (Yan et al., CVPR 2025), frozen; inference exactly as the authors' eval_hf.py
#     (RGB in [0,1], reflect-pad to a multiple of 8, alpha_s = alpha_i = gamma = 1.0, gated = gated2 = True)
import subprocess, sys, cv2, numpy as np, torch.nn.functional as F
from tqdm import tqdm
if not Path('/kaggle/working/HVI-CIDNet').exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/Fediory/HVI-CIDNet', '/kaggle/working/HVI-CIDNet'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'einops', 'safetensors', 'huggingface_hub'], check=True)
sys.path.insert(0, '/kaggle/working/HVI-CIDNet')
from net.CIDNet import CIDNet
from huggingface_hub import hf_hub_download
import safetensors.torch as sf
HF_ID = 'Fediory/HVI-CIDNet-LOLv1-wperc'
cid = CIDNet().cuda().eval()
sd = sf.load_file(hf_hub_download(repo_id=HF_ID, filename='model.safetensors'))
res = cid.load_state_dict(sd, strict=False)
assert not res.missing_keys and not res.unexpected_keys, f'weights do not match: {res}'   # eval_hf uses strict=False
cid.trans.alpha_s = 1.0; cid.trans.alpha = 1.0; cid.trans.gated = True; cid.trans.gated2 = True
MAX_SIDE = 1280   # large photos are downscaled before enhancement (the detectors see 640 px anyway)
@torch.no_grad()
def cidnet(bgr):
    h0, w0 = bgr.shape[:2]; s = min(1.0, MAX_SIDE / max(h0, w0))
    if s < 1: bgr = cv2.resize(bgr, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].astype(np.float32) / 255)).permute(2, 0, 1)[None].cuda()
    h, w = x.shape[2:]; f = 8
    H, Wd = ((h + f) // f) * f, ((w + f) // f) * f
    x = F.pad(x, (0, Wd - w, 0, H - h), 'reflect')
    y = torch.clamp(cid(x), 0, 1)[:, :, :h, :w]
    return (y[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)
root = D / 'cidnet'
for split in ('train', 'val', 'test'):
    (root / 'images' / split).mkdir(parents=True, exist_ok=True)
    shutil.copytree(A / 'labels' / split, root / 'labels' / split, dirs_exist_ok=True)
    for p in tqdm(sorted((D / 'raw/images' / split).iterdir()), desc=f'cidnet/{split}'):
        dst = root / 'images' / split / p.name
        if not dst.exists():
            cv2.imwrite(str(dst), cidnet(cv2.imread(str(p))))
make_yaml(root)
# mean brightness check on 100 test images (same statistic as in the paper: raw 34.4, Zero-DCE 82.4 at 640 px)
import random; random.seed(0)
ps = random.sample(sorted((D / 'raw/images/test').iterdir()), 100)
mb = lambda d: float(np.mean([cv2.resize(cv2.imread(str(d / p.name)), (640, 640)).mean() for p in ps]))
print('mean pixel raw %.1f  cidnet %.1f' % (mb(D / 'raw/images/test'), mb(root / 'images/test')))
cv2.imwrite('/kaggle/working/cidnet_example.jpg', np.hstack([cv2.resize(cv2.imread(str(D / 'raw/images/test' / ps[0].name)), (640, 480)),
                                                            cv2.resize(cv2.imread(str(root / 'images/test' / ps[0].name)), (640, 480))]))
print('HVI-CIDNet dataset ready')"""

RT = "rtdetr-l.pt"
NB_OFF = [
    ("md", """# Revision experiments 1: official ExDark split, and YOLO11x trained for 50 epochs
Settings: **Accelerator GPU (T4 x2 or P100)**, **Internet ON**, add input dataset **washingtongold/exdark-dataset**,
then *Save Version -> Save & Run All*. Results: `/kaggle/working/results_rev1.json` (written after every run)."""),
    ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3], ("code", ZERODCE_ONLY), ("code", OFFICIAL_CELL.replace("__OFF__", OFF_B85)),
    ("code", "RESULTS = 'results_rev1.json'\n"
             "RUNS = [(f'off_yolov8n_{ds}_s{s}', 'yolov8n.pt', f'official_{ds}', dict(epochs=15, batch=16, seed=s))\n"
             "        for s in (0, 1, 2) for ds in ('raw', 'zerodce')]\n"
             f"RUNS += [('off_rtdetr_raw_s0', '{RT}', 'official_raw', dict(epochs=15, batch=8, seed=0)),\n"
             "         ('yolo11x_common_50ep', 'yolo11x.pt', 'raw', dict(epochs=50, batch=8, seed=0))]"),
    ("code", TRAIN_EVAL),
]

NB_CID = [
    ("md", """# Revision experiments 2: HVI-CIDNet (CVPR 2025) as a modern frozen enhancer
Settings: **Accelerator GPU (T4 x2 or P100)**, **Internet ON** (git clone + Hugging Face weights), input dataset
**washingtongold/exdark-dataset**, then *Save & Run All*. Results: `/kaggle/working/results_rev2.json`."""),
    ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3], ("code", CIDNET_CELL),
    ("code", "RESULTS = 'results_rev2.json'\n"
             "RUNS = [(f'yolov8n_{ds}_s{s}', 'yolov8n.pt', ds, dict(epochs=15, batch=16, seed=s))\n"
             "        for s in (0, 1, 2) for ds in ('raw', 'cidnet')]\n"
             f"RUNS.append(('rtdetr_cidnet_s0', '{RT}', 'cidnet', dict(epochs=15, batch=8, seed=0)))"),
    ("code", TRAIN_EVAL),
]

NB_RTS = [
    ("md", """# Revision experiments 3: RT-DETR-L with enhancement, seeds 1 and 2
Seed 0 of every input and raw seeds 0-2 were run earlier on Kaggle. Settings: **GPU**, **Internet ON**, input dataset
**washingtongold/exdark-dataset**, *Save & Run All*. Results: `/kaggle/working/results_rev3.json`."""),
    ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3], ("code", ENH), ("code", SCI_CELL),
    ("code", "RESULTS = 'results_rev3.json'\n"
             f"RUNS = [(f'rtdetr_{{ds}}_s{{s}}', '{RT}', ds, dict(epochs=15, batch=8, seed=s))\n"
             "        for s in (1, 2) for ds in ('clahe', 'zerodce', 'sci')]"),
    ("code", TRAIN_EVAL),
]

# rev3 split over the two accounts (GPU quota): 3a = seed 1 CLAHE / Zero-DCE, 3b = seed 1 SCI + seed 2 all
NB_RT_A = [NB_RTS[0], ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3], ("code", ENH),
           ("code", "RESULTS = 'results_rev3a.json'\n"
                    f"RUNS = [(f'rtdetr_{{ds}}_s1', '{RT}', ds, dict(epochs=15, batch=8, seed=1)) for ds in ('clahe', 'zerodce')]"),
           ("code", TRAIN_EVAL)]
NB_RT_B = [NB_RTS[0], ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3], ("code", ENH), ("code", SCI_CELL),
           ("code", "RESULTS = 'results_rev3b.json'\n"
                    f"RUNS = [('rtdetr_sci_s1', '{RT}', 'sci', dict(epochs=15, batch=8, seed=1))]\n"
                    f"RUNS += [(f'rtdetr_{{ds}}_s2', '{RT}', ds, dict(epochs=15, batch=8, seed=2)) for ds in ('clahe', 'zerodce', 'sci')]"),
           ("code", TRAIN_EVAL)]

# rev4: equal 50-epoch budget for RT-DETR-L (YOLOv8n and YOLO11x already have 50-epoch runs)
NB_RT50 = [("md", """# Revision experiment 4: RT-DETR-L trained for 50 epochs with the common recipe
Settings: **GPU**, **Internet ON**, input dataset **washingtongold/exdark-dataset**. Results: `/kaggle/working/results_rev4.json`."""),
           ("code", GPU_CHECK), BASE[1], BASE[2], BASE[3],
           ("code", "RESULTS = 'results_rev4.json'\n"
                    f"RUNS = [('rtdetr_raw_50ep', '{RT}', 'raw', dict(epochs=50, batch=8, seed=0))]"),
           ("code", TRAIN_EVAL)]

if __name__ == "__main__":
    build(NB_OFF, R / "kaggle/rev1_official_split_yolo11x50.ipynb")
    build(NB_CID, R / "kaggle/rev2_cidnet.ipynb")
    build(NB_RTS, R / "kaggle/rev3_rtdetr_enh_seeds.ipynb")
    build(NB_RT_A, R / "kaggle/rev3a_rtdetr_seed1.ipynb")
    build(NB_RT_B, R / "kaggle/rev3b_rtdetr_seed1sci_seed2.ipynb")
    build(NB_RT50, R / "kaggle/rev4_rtdetr_50ep.ipynb")
