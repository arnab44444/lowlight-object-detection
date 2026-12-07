"""
Builds runs/benchmark_summary.csv and the Pareto plot from runs/benchmark/<ID>.json.

Contains no hand-typed results: every number comes from the JSON files written by
src/evaluation/run_test_benchmark.py. If a value was never measured, it stays empty.

    python -m src.evaluation.benchmark_summary
"""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLUMNS = ["id", "experiment", "detector", "enhancement", "split", "metric", "precision", "recall",
           "map50", "map50_95", "n_images", "enhancement_ms", "latency_ms", "latency_ms_std", "fps",
           "peak_vram_mb", "latency_frames", "device", "measured_on", "error"]


def _row(d):
    acc, lat, env = d.get("accuracy", {}), d.get("latency", {}), d.get("env", {})
    return {
        "id": d["id"], "experiment": d.get("experiment"), "detector": d.get("detector"),
        "enhancement": d.get("enhancement"), "split": d.get("split"), "metric": acc.get("metric"),
        "precision": acc.get("precision"), "recall": acc.get("recall"),
        "map50": acc.get("map50"), "map50_95": acc.get("map50_95"), "n_images": acc.get("n_images"),
        "enhancement_ms": lat.get("enhancement_ms_mean"), "latency_ms": lat.get("latency_ms_mean"),
        "latency_ms_std": lat.get("latency_ms_std"), "fps": lat.get("fps"),
        "peak_vram_mb": lat.get("peak_vram_mb"), "latency_frames": lat.get("n_frames"),
        "device": env.get("device"), "measured_on": env.get("date"), "error": d.get("error"),
    }


def pareto_front(df, x="latency_ms", y="map50"):
    """Points not beaten by any faster-or-equal point."""
    best, keep = -1.0, []
    for idx, r in df.sort_values([x, y], ascending=[True, False]).iterrows():
        if r[y] > best:
            keep.append(idx)
            best = r[y]
    return df.loc[keep]


def plot_pareto(df, save_paths):
    d = df.dropna(subset=["latency_ms", "map50"]).copy()
    if d.empty:
        print("[Summary] No experiment has both accuracy and latency yet; plot skipped.")
        return
    fig, ax = plt.subplots(figsize=(9, 6), dpi=200)
    std = d["latency_ms_std"].fillna(0)
    xerr = [std.clip(upper=d["latency_ms"]), std]  # keep the lower bar above 0 ms
    ax.errorbar(d["latency_ms"], d["map50"] * 100, xerr=xerr, fmt="o",
                ms=7, capsize=3, zorder=3, color="#1f4e79")
    # hand-placed label offsets (points) so neighbouring experiments do not overlap
    offsets = {"A": (-22, 12), "B": (4, -26), "C": (-34, -26), "D": (8, -6), "E": (4, 12),
               "F": (-70, 12), "G": (8, -6), "H": (-30, 34)}
    short = {"G": "Joint Zero-DCE + YOLOv8n (old custom loop)", "H": "Joint Zero-DCE + YOLOv8n (Ultralytics trainer)"}
    for _, r in d.iterrows():
        star = "*" if str(r["metric"]).startswith("COCO") else ""
        exp = str(r["experiment"])
        name = exp if (str(r["detector"]).split()[0] in exp or "ensemble" in exp.lower()) else f"{r['detector']} {exp.lower()}"
        name = short.get(r["id"], name)
        ax.annotate(f"{r['id']}{star}: {name}\n{r['map50']*100:.1f}%, {r['latency_ms']:.1f} ms",
                    (r["latency_ms"], r["map50"] * 100), xytext=offsets.get(r["id"], (6, 4)),
                    textcoords="offset points", fontsize=7.5)
    ax.margins(x=0.08, y=0.10)
    front = pareto_front(d).sort_values("latency_ms")
    ax.plot(front["latency_ms"], front["map50"] * 100, "--", color="#2e7d32", label="Pareto frontier")
    ax.axvline(1000 / 30, ls=":", color="#c62828", label="30 FPS (33.3 ms)")
    ax.set_xlabel("End-to-end latency per frame, batch 1 (ms)")
    ax.set_ylabel("mAP@50 on ExDark test split (%)")
    ax.set_title("Accuracy vs latency, ExDark test split")
    if d["metric"].astype(str).str.startswith("COCO").any():
        fig.text(0.01, 0.01, "* WBF ensemble scored with COCO-style mAP; compare it with the single models "
                 "in F.json, not directly with the other points.", fontsize=7)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for p in save_paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p)
        print(f"[Summary] Saved {p}")
    plt.close(fig)


def build_summary(bench_dir=PROJECT_ROOT / "runs/benchmark",
                  out_csv=PROJECT_ROOT / "runs/benchmark_summary.csv",
                  plot_paths=(PROJECT_ROOT / "pareto_frontier.png",
                              PROJECT_ROOT / "runs/pareto_frontier_comparison.png")):
    rows = []
    for f in sorted(Path(bench_dir).glob("*.json")):
        d = json.loads(f.read_text())
        if "id" in d:
            rows.append(_row(d))
    if not rows:
        print(f"[Summary] No results in {bench_dir}. Run src/evaluation/run_test_benchmark.py first.")
        return None
    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("id")
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[Summary] Saved {out_csv}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df[["id", "detector", "enhancement", "precision", "recall", "map50", "map50_95",
                  "latency_ms", "fps", "peak_vram_mb"]].to_string(index=False))
    plot_pareto(df, plot_paths)
    return df


if __name__ == "__main__":
    build_summary()
