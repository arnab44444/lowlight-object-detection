"""Statistics for the revision experiments (Kaggle results_rev1/2/3.json) -> runs/revision/summary.json.

Welch t-test (95% CI), Welch TOST (margin 1 mAP point, 90% CI) for every enhancement-vs-raw comparison with
three seeds; single-seed runs are reported as values only.
    python src/evaluation/revision_stats.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_checks import tost  # noqa: E402

R = Path(__file__).resolve().parents[2]
K = R / "kaggle"
MARGIN = 1.0


def load(name):
    f = K / name
    return json.loads(f.read_text()) if f.exists() else {}


def welch(a, b):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    h = stats.t.ppf(0.975, df) * se
    p = 2 * (1 - stats.t.cdf(abs(d) / se, df))
    return float(d), (float(d - h), float(d + h)), float(p)


def compare(label, enh, raw, out):
    row = {"n": [len(enh["map50"]), len(raw["map50"])]}
    for k in ("map50", "map50_95"):
        a, b = np.array(enh[k]) * 100, np.array(raw[k]) * 100
        d, ci, p = welch(a, b)
        _, ci90, pt = tost(a, b, MARGIN)
        row[k] = dict(enh=f"{a.mean():.2f} ± {a.std(ddof=1):.2f}", raw=f"{b.mean():.2f} ± {b.std(ddof=1):.2f}",
                      diff=round(d, 2), ci95=[round(ci[0], 2), round(ci[1], 2)], p_welch=round(p, 4),
                      p_tost=round(pt, 4), upper95_one_sided=round(ci90[1], 2))
    out[label] = row
    print(label, json.dumps(row))


def seeds(res, fmt, ids):
    runs = [res.get(fmt.format(s)) for s in ids]
    if not all(isinstance(r, dict) for r in runs):
        return None
    return {k: [r[k] for r in runs] for k in ("map50", "map50_95")}


def main():
    r1, r2 = load("results_rev1.json"), load("results_rev2.json")
    r3 = {**load("results_rev3.json"), **load("results_rev3a.json"), **load("results_rev3b.json")}
    out = {"margin": MARGIN}
    # official split, YOLOv8n raw vs frozen Zero-DCE
    raw, zd = seeds(r1, "off_yolov8n_raw_s{}", (0, 1, 2)), seeds(r1, "off_yolov8n_zerodce_s{}", (0, 1, 2))
    if raw and zd:
        compare("official|zerodce_vs_raw|yolov8n", zd, raw, out)
    for k in ("off_rtdetr_raw_s0", "yolo11x_common_50ep"):
        if k in r1:
            out[k] = {m: round(r1[k][m] * 100, 2) for m in ("map50", "map50_95", "precision", "recall")}
            print(k, out[k])
    if raw and "off_rtdetr_raw_s0" in r1:
        out["official|rtdetr_s0_minus_yolov8n_mean"] = {
            m: round((r1["off_rtdetr_raw_s0"][m] - np.mean(raw[m])) * 100, 2) for m in ("map50", "map50_95")}
    # HVI-CIDNet, YOLOv8n (paired on the same Kaggle GPU)
    raw2, cid = seeds(r2, "yolov8n_raw_s{}", (0, 1, 2)), seeds(r2, "yolov8n_cidnet_s{}", (0, 1, 2))
    if raw2 and cid:
        compare("cidnet_vs_raw|yolov8n", cid, raw2, out)
    if "rtdetr_cidnet_s0" in r2:
        out["rtdetr_cidnet_s0"] = {m: round(r2["rtdetr_cidnet_s0"][m] * 100, 2) for m in ("map50", "map50_95", "recall")}
        print("rtdetr_cidnet_s0", out["rtdetr_cidnet_s0"])
    # RT-DETR-L with enhancement, three seeds (seed 0: earlier Kaggle run; SCI seed 0: local GPU)
    r0, rs = load("results.json"), load("results_seeds.json")
    sci_local = json.loads((R / "runs/sci/results.json").read_text())
    rt_raw = {k: [r0["raw"][k], rs["D_seed1"][k], rs["D_seed2"][k]] for k in ("map50", "map50_95")}
    seed0 = {"clahe": r0.get("clahe"), "zerodce": r0.get("zerodce"),
             "sci": next((v for kk, v in sci_local.items() if "rtdetr" in kk), None)}
    for ds in ("clahe", "zerodce", "sci"):
        runs = [seed0[ds], r3.get(f"rtdetr_{ds}_s1"), r3.get(f"rtdetr_{ds}_s2")]
        if all(isinstance(x, dict) for x in runs):
            compare(f"rtdetr|{ds}_vs_raw", {k: [x[k] for x in runs] for k in ("map50", "map50_95")}, rt_raw, out)
    # Holm over the RT-DETR-L enhancement comparisons (Welch p) and over TOST p
    keys = [k for k in out if k.startswith("rtdetr|")]
    for metric in ("map50", "map50_95"):
        for test in ("p_welch", "p_tost"):
            ps = sorted((out[k][metric][test], k) for k in keys)
            adj, run = {}, 0.0
            for i, (p, k) in enumerate(ps):
                run = max(run, min(1.0, p * (len(ps) - i)))
                adj[k] = round(run, 4)
            for k in keys:
                out[k][metric][test + "_holm"] = adj[k]
    d = R / "runs/revision"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    print("saved", d / "summary.json")


if __name__ == "__main__":
    main()
