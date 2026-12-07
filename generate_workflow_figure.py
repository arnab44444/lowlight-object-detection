"""
Fig. 1 of the final thesis proposal: workflow of the study (no results shown).

Redraws the figure of "Thesis_Proposal_Low_Light_Detection_Proposal Report final.docx" with the facts corrected
(Nov 2026): actual split sizes, the augmentation actually used (hsv_v 0.4 / close_mosaic 10; only YOLOv11-x
uses 0.6 / 5), WBF settings chosen on validation instead of fixed 0.60/0.40 weights, and Exp H.
Same layout and aspect ratio (1745 x 1148 px) as the original so it can replace it in the .docx.

    python generate_workflow_figure.py            -> proposal_workflow_figure.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

W, H = 1745, 1148  # pixels of the original figure; drawn in a pixel coordinate system


def box(ax, x, y, w, h, title, body, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14", lw=3, fc="white", ec="black",
                                ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 48, title, ha="center", va="center", fontsize=21, fontweight="bold", family="serif")
    ax.text(x + w / 2, y + (h - 70) / 2, body, ha="center", va="center", fontsize=17, family="serif", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=3, ls="--" if dashed else "-", color="black", mutation_scale=22))


def make_figure(path="proposal_workflow_figure.png"):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # top row (y measured from the bottom)
    box(ax, 47, 817, 473, 194, "1. ExDark dataset", "7,363 images, 12 classes\nsplit 3,670 / 1,701 / 1,991")
    box(ax, 635, 817, 473, 194, "2. Preprocessing", "640×640 resize, normalisation\nHSV-V 0.4, close_mosaic=10\n(YOLOv11-x: 0.6 / 5)")
    box(ax, 1225, 817, 473, 194, "Planned: base-paper run",
        "CIDNet → RetinaNet (jointly\ntrained), planned on same split", dashed=True)
    arrow(ax, 520, 914, 635, 914)
    arrow(ax, 1108, 914, 1225, 914, dashed=True)

    # middle row
    box(ax, 47, 478, 473, 255, "3a. Decoupled baselines",
        "Exp A: YOLOv8n on raw images\nExp B: CLAHE → YOLOv8n\nExp C: Zero-DCE → YOLOv8n")
    box(ax, 605, 478, 503, 255, "3b. Direct detectors", "Exp D: RT-DETR-L on raw images\nExp E: YOLOv11-x on raw images")
    box(ax, 1193, 478, 505, 255, "3c. Task-driven joint",
        "Zero-DCE + YOLOv8n trained\nend-to-end with detection loss\n(Exp G: custom loop;\nExp H: Ultralytics trainer)")
    arrow(ax, 635, 820, 290, 733)
    arrow(ax, 871, 817, 858, 733)
    arrow(ax, 985, 820, 1410, 733)

    # bottom row
    box(ax, 480, 154, 598, 210, "4. Weighted Boxes Fusion",
        "Exp F: RT-DETR-L + YOLOv11-x\nweights, IoU and score rule\nchosen on the validation split")
    box(ax, 1193, 154, 505, 210, "5. Evaluation",
        "held-out test split (1,991 images)\nPrecision, Recall, mAP@50,\nmAP@50:95, latency, FPS, VRAM")
    arrow(ax, 855, 478, 783, 364)
    arrow(ax, 1446, 478, 1446, 364)
    arrow(ax, 1078, 259, 1193, 259)
    ax.plot([284, 284, 1446], [484, 97, 97], color="black", lw=3)
    arrow(ax, 1446, 97, 1446, 154)

    ax.text(52, 34, "Workflow only (no results shown). Solid boxes: Exp. A–H implemented; dashed box: planned.",
            fontsize=16, style="italic", family="serif", va="center")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    make_figure()
