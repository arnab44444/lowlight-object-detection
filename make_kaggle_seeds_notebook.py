"""
Builds kaggle/rtdetr_D_seeds.ipynb: extra seeds (1, 2) of the proposed model D (RT-DETR-L on raw images) on Kaggle.

Reuses the install / embedded-assets / dataset cells of make_kaggle_notebook.py, so data, labels, split and training
settings are identical to Exp D. Seed 0 on Kaggle hardware is the "raw" run of kaggle/results.json.

    python make_kaggle_seeds_notebook.py
"""
import nbformat as nbf

from make_kaggle_notebook import CELLS as BASE, R, assets_b64

OUT = R / "kaggle/rtdetr_D_seeds.ipynb"

CELLS = [
("md", """# Exp D (RT-DETR-L, raw) - extra seeds 1 and 2
Same data, labels, split and settings as Exp D; only `seed` changes. Seed 0 on Kaggle = the `raw` run of the
enhancement-study notebook. Results: `/kaggle/working/results_seeds.json`."""),
BASE[1], BASE[2], BASE[3],
("code", """# --- training: identical to Exp D except the seed
import json, time, traceback, torch
from ultralytics import RTDETR
KW = dict(epochs=15, batch=8, imgsz=640, device=0, workers=4, close_mosaic=10, hsv_v=0.4,
          deterministic=True, optimizer='auto', lr0=0.01, plots=False, project=str(W / 'runs'), exist_ok=True)
SEEDS = [1, 2]
assert torch.cuda.is_available(), 'NO GPU: Session options -> Accelerator -> GPU T4 x2 / P100, then run again'
times = {}
for s in SEEDS:
    run = f'D_seed{s}'
    if (W / 'runs' / run / 'weights/best.pt').exists():
        print(run, 'already trained'); continue
    t0 = time.time()
    RTDETR('rtdetr-l.pt').train(data=str(D / 'raw/data.yaml'), name=run, seed=s, **KW)   # errors stop the notebook
    times[run] = (time.time() - t0) / 3600
    torch.cuda.empty_cache()
    print(run, f'{times[run]:.2f} h')"""),
("code", """# --- evaluation on the test split (same protocol as locally)
results = {}
for s in SEEDS:
    run = f'D_seed{s}'
    w = W / 'runs' / run / 'weights/best.pt'
    if not w.exists():
        results[run] = 'not trained'; continue
    m = RTDETR(str(w)).val(data=str(D / 'raw/data.yaml'), split='test', imgsz=640, batch=16, conf=0.001, iou=0.7,
                           plots=False, verbose=False, device=0, project=str(W / 'val'), name=run, exist_ok=True)
    results[run] = dict(seed=s, map50=float(m.box.map50), map50_95=float(m.box.map), precision=float(m.box.mp),
                        recall=float(m.box.mr), train_hours=times.get(run),
                        per_class_map50_95={m.names[i]: float(v) for i, v in enumerate(m.box.maps)})
    print(run, {k: v for k, v in results[run].items() if k != 'per_class_map50_95'})
(W / 'results_seeds.json').write_text(json.dumps(results, indent=1))
print('saved results_seeds.json')"""),
]


def main():
    nb = nbf.v4.new_notebook()
    a = assets_b64()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src.replace("__ASSETS__", a))
                for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, OUT)
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
