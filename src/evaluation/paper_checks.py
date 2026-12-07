"""
Extra checks for the journal manuscript (CPU only, no training):

  1. near-duplicates between ExDark splits (perceptual dHash, Hamming distance <= 4 of 64 bits)
  2. bootstrap 95 % CIs for the external image-level metrics (cached scores, 2,000 resamples)
  3. equivalence tests (TOST, Welch) of the enhancement variants against Exp A, margin +-1 mAP point

    python -m src.evaluation.paper_checks
Outputs: runs/pilots/near_duplicates.json, runs/external_cv/bootstrap.csv, runs/seeds/equivalence.json
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats

R = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
HAMMING = 4
MARGIN = 1.0
N_BOOT = 2000


def dhash(path, size=8):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def near_duplicates():
    hashes, names = {}, {}
    for s in SPLITS:
        files = sorted((R / f"data/processed/yolo_format/images/{s}").iterdir())
        names[s] = [f.name for f in files]
        hashes[s] = np.stack([dhash(f) for f in files])
    out = {"method": f"dHash 64 bit, Hamming distance <= {HAMMING}", "pairs": {}}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        ha, hb = np.unpackbits(hashes[a], axis=1), np.unpackbits(hashes[b], axis=1)
        found = []
        for i in range(0, len(hb), 256):
            d = (hb[i:i + 256, None, :] != ha[None, :, :]).sum(2)
            for j, k in zip(*np.where(d <= HAMMING)):
                found.append((names[b][i + j], names[a][k], int(d[j, k])))
        out["pairs"][f"{b}-{a}"] = {"count": len(found), f"unique_{b}_images": len({f[0] for f in found}),
                                     "examples": found[:20]}
        print(f"{b} vs {a}: {len(found)} near-duplicate pairs ({len({f[0] for f in found})} {b} images)")
    (R / "runs/pilots/near_duplicates.json").write_text(json.dumps(out, indent=1))
    return out


def bootstrap_external():
    from src.evaluation.external_cv import CLASSES, load_manifest, metrics
    rows = load_manifest()
    labels = np.array([CLASSES.index(r["cls"]) for r in rows])
    ds = np.array([r["dataset"] for r in rows])
    unedited = np.array([r["dataset"] == "edited" and "real" in r["also_in"].split("|") for r in rows])
    rng = np.random.default_rng(0)
    table = []
    for model in ("A", "E", "D", "D-opt"):
        scores = np.load(R / f"runs/external_cv/scores_{model}.npz")["scores"]
        for name in ("real", "edited", "real+edited"):
            m = (ds == name) & ~unedited
            s, y = scores[m], labels[m]
            point = metrics(s, y)[0]
            boot = {k: [] for k in ("top1_acc", "hit@0.25", "image_mAP")}
            for _ in range(N_BOOT):
                idx = rng.integers(0, len(y), len(y))
                mb = metrics(s[idx], y[idx])[0]
                for k in boot:
                    boot[k].append(mb[k])
            row = {"model": model, "dataset": name, "n": int(m.sum())}
            for k, v in boot.items():
                lo, hi = np.percentile(v, [2.5, 97.5])
                row[k] = f"{point[k] * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]"
            table.append(row)
            print(row)
    with open(R / "runs/external_cv/bootstrap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def tost(a, b, margin):
    """Welch TOST for |mean(a) - mean(b)| < margin; returns (diff, 90% CI, p_TOST)."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    p_low = 1 - stats.t.cdf((d + margin) / se, df)
    p_up = stats.t.cdf((d - margin) / se, df)
    h = stats.t.ppf(0.95, df) * se
    return float(d), (float(d - h), float(d + h)), float(max(p_low, p_up))


def equivalence():
    import pandas as pd
    s = pd.read_csv(R / "runs/seeds/summary.csv").set_index("id")
    vals = {e: {k: np.array([float(x) for x in str(s.loc[e, f"{k}_seeds"]).split(" / ")])
                for k in ("map50", "map50_95")} for e in s.index}
    out = {"margin": MARGIN, "test": "Welch TOST vs A, 90% CI", "results": {}}
    for e in ("B", "C", "H"):
        for k in ("map50", "map50_95"):
            d, ci, p = tost(vals[e][k], vals["A"][k], MARGIN)
            out["results"][f"{e}|{k}"] = dict(diff=d, ci90=ci, p_tost=p, upper_95_one_sided=ci[1])
            print(e, k, f"diff {d:+.2f}, 90% CI [{ci[0]:+.2f}, {ci[1]:+.2f}], p_TOST {p:.3f}")
    (R / "runs/seeds/equivalence.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    equivalence()
    bootstrap_external()
    near_duplicates()
