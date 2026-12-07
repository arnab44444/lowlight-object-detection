"""
Analysis figures from the project's result files (no training, no GPU):

  per_class_ap.png      AP@50 per class, YOLOv8n (A) vs RT-DETR-L (D), test split
  training_curves.png   validation mAP per epoch (A, E, D) and train/val loss (A, D)
  seed_forest.png       difference to YOLOv8n with 95% CI over three seeds (B, C, H, S, D) + equivalence margin
  size_recall.png       recall by object size (A, E, D), test split
  pr_curves.png         test-split precision-recall curves (A, E, D)     -- needs data/*.npz from run_test_curves.py
  confusion_matrix.png  normalised test-split confusion matrix of D       -- needs data/D.npz

    python analysis_figures/make_analysis_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False})
CLASSES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table']
COL = {"A": "#7f7f7f", "E": "#4c72b0", "D": "#111111"}
LAB = {"A": "YOLOv8n (A)", "E": "YOLO11x (E)", "D": "RT-DETR-L (D)"}
RUNS = {"A": "yolov8n_raw_baseline-2", "E": "yolo11x_lowlight_aug-2", "D": "rtdetr_raw_experiment"}


def per_class_ap():
    J = {e: json.loads((R / f"runs/benchmark/{e}.json").read_text())["accuracy"]["per_class_map50"] for e in "AD"}
    a = np.array([J["A"][c] * 100 for c in CLASSES])
    d = np.array([J["D"][c] * 100 for c in CLASSES])
    order = np.argsort(d - a)[::-1]
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.bar(x - 0.2, a[order], 0.4, color=COL["A"], label=LAB["A"])
    ax.bar(x + 0.2, d[order], 0.4, color=COL["D"], label=LAB["D"])
    for i, k in enumerate(order):
        ax.text(i + 0.2, d[k] + 1, f"+{d[k] - a[k]:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [CLASSES[k] for k in order], rotation=35, ha="right")
    ax.set_ylabel("AP@50 (%)"), ax.set_ylim(0, 112)
    ax.set_title("Per-class AP@50 on the ExDark test split (sorted by gain)", fontsize=10.5)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(), fig.savefig(HERE / "per_class_ap.png"), plt.close(fig)


def training_curves():
    def load(run):
        rows = list(csv.DictReader(open(R / f"runs/train/{run}/results.csv", encoding="utf-8")))
        return {k.strip(): np.array([float(r[k]) for r in rows]) for k in rows[0]}
    D = {e: load(r) for e, r in RUNS.items()}
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for e, d in D.items():
        axs[0].plot(d["epoch"], d["metrics/mAP50(B)"] * 100, "-o", ms=3, color=COL[e], label=LAB[e])
        axs[0].plot(d["epoch"], d["metrics/mAP50-95(B)"] * 100, "--", color=COL[e], lw=1)
    axs[0].set_title("Validation mAP per epoch\n(solid: mAP@50, dashed: mAP@50-95)", fontsize=9.5)
    axs[0].set_xlabel("Epoch"), axs[0].set_ylabel("mAP (%)"), axs[0].legend(frameon=False, fontsize=8)
    for ax, e, parts in ((axs[1], "A", ("box_loss", "cls_loss", "dfl_loss")), (axs[2], "D", ("giou_loss", "cls_loss", "l1_loss"))):
        d = D[e]
        tr = sum(d[f"train/{p}"] for p in parts)
        va = sum(d[f"val/{p}"] for p in parts)
        ax.plot(d["epoch"], tr, "-o", ms=3, color="black", label="train")
        ax.plot(d["epoch"], va, "-s", ms=3, color="#9a9a9a", label="validation")
        ax.set_title(f"{LAB[e]}: total loss ({' + '.join(p.replace('_loss', '') for p in parts)})", fontsize=9.5)
        ax.set_xlabel("Epoch"), ax.set_ylabel("Loss"), ax.legend(frameon=False, fontsize=8)
    for ax in axs:
        ax.axvline(5.5, color="#bbbbbb", lw=0.8, ls=":")
    fig.text(0.5, -0.02, "Dotted line: mosaic augmentation switched off for the last 10 epochs (close_mosaic = 10).",
             ha="center", fontsize=8)
    fig.tight_layout(), fig.savefig(HERE / "training_curves.png", bbox_inches="tight"), plt.close(fig)


def seed_stats():
    _bn = (R / "docs_team/make_team_report_bn.py").read_text(encoding="utf-8")
    shared = _bn.split("# ------------------------------------------------------------------ content")[0]
    shared = shared.replace('HERE = Path(__file__).resolve().parent', f'HERE = Path(r"{R / "docs_team"}")')
    g = {}
    exec(compile(shared, "shared", "exec"), g)
    return g


def seed_forest(g):
    STAT, EQV = g["STAT"], g["EQV"]
    items = [("B", "CLAHE"), ("C", "Zero-DCE (frozen)"), ("S", "SCI (frozen)"), ("H", "Joint Zero-DCE"), ("D", "RT-DETR-L")]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    for ax, sub in ((axs[0], items[:4]), (axs[1], items[4:])):
        for i, (e, n) in enumerate(sub):
            d, lo, hi = STAT["map50"][e][:3]
            ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color="black", capsize=4, ms=6)
            ax.text(hi + 0.08, i, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8)
        ax.set_yticks(range(len(sub)), [n for _, n in sub]), ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Δ mAP@50 vs. YOLOv8n (points)")
    axs[0].axvspan(-1, 1, color="#e6e6e6", zorder=0, label="±1-point equivalence margin")
    axs[0].set_xlim(-2.6, 2.4), axs[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    axs[0].set_title("Image enhancement + YOLOv8n", fontsize=10)
    axs[1].set_xlim(-1, 17), axs[1].set_title("Changing the detector", fontsize=10)
    fig.suptitle("Three seeds, Welch 95% confidence intervals (ExDark test split)", fontsize=10.5, y=1.02)
    fig.tight_layout(), fig.savefig(HERE / "seed_forest.png", bbox_inches="tight"), plt.close(fig)


def size_recall():
    cm = json.loads((R / "runs/pilots/detection_counts_test.json").read_text())
    sizes = ["small", "medium", "large"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for i, e in enumerate("AED"):
        v = [cm["models"][e]["recall_by_size"][s] * 100 for s in sizes]
        bars = ax.bar(x + (i - 1) * 0.27, v, 0.27, color=COL[e], label=LAB[e])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 1, f"{val:.0f}", ha="center", fontsize=7.5)
    n = cm["objects_by_size"]
    ax.set_xticks(x, [f"Small (<1%)\nn={n['small']:,}", f"Medium (1–5%)\nn={n['medium']:,}", f"Large (≥5%)\nn={n['large']:,}"])
    ax.set_ylabel("Recall (%)"), ax.set_ylim(0, 105)
    ax.set_title("Recall by object size (box area / image), conf ≥ 0.25", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(), fig.savefig(HERE / "size_recall.png"), plt.close(fig)


def pr_curves():
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    for e in "AED":
        f = HERE / "data" / f"{e}.npz"
        if not f.exists():
            return False
        z = np.load(f)
        ax.plot(z["px"], z["pr"].mean(0), color=COL[e], lw=1.8, label=f"{LAB[e]}  mAP@50 = {float(z['map50']) * 100:.1f}")
    ax.set_xlabel("Recall"), ax.set_ylabel("Precision"), ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    ax.set_title("Precision–recall (mean over 12 classes, IoU 0.5)\nExDark test split", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left"), ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout(), fig.savefig(HERE / "pr_curves.png"), plt.close(fig)
    return True


def confusion(eid="D"):
    f = HERE / "data" / f"cm_{eid}_conf025.npz"      # from run_confusion.py (conf 0.25)
    if not f.exists():
        return False
    z = np.load(f)
    cm = z["cm"]                                 # rows: predicted (12 classes + background), cols: true
    names = list(z["names"]) + ["background"]
    norm = cm / np.maximum(cm.sum(0, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    im = ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            if norm[i, j] >= 0.03:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6.3,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("True class"), ax.set_ylabel("Predicted class")
    ax.set_title(f"Confusion matrix of {LAB[eid]} (column-normalised)\nExDark test split, conf ≥ 0.25, IoU ≥ 0.45",
                 fontsize=10)
    fig.colorbar(im, fraction=0.046, pad=0.03)
    fig.tight_layout(), fig.savefig(HERE / f"confusion_matrix_{eid}.png"), plt.close(fig)
    return True


if __name__ == "__main__":
    per_class_ap()
    training_curves()
    seed_forest(seed_stats())
    size_recall()
    print("PR curves:", pr_curves(), "| confusion D:", confusion("D"), "| confusion A:", confusion("A"))
    print("figures in", HERE)
