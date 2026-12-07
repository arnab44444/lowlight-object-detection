"""
Visual Image Comparison Generator.
Side-by-side grid of what each pipeline feeds to its detector:
1. Raw low-light image (ExDark)
2. CLAHE (the precomputed ExDark_CLAHE image)
3. Pre-trained Zero-DCE, frozen (weights/zero_dce.pth, i.e. the rebuilt ExDark_ZERO-DCE image)
4. Zero-DCE after joint training with YOLOv8n (the DCE stage of Exp H)

Fixed in Nov 2026: column 4 now uses the DCE of Exp H (runs/train/joint_dce_yolov8n_ultra) instead of
the old Exp G checkpoint, and the requested sample_ids are used instead of the first three files.

    python -m src.evaluation.generate_visual_comparison [--device cpu]
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from src.enhancement.deep_enhancers import DeepEnhancerWrapper

R = PROJECT_ROOT
SAMPLES = ("2015_00002.png", "2015_00009.jpg", "2015_00010.jpg")  # first three test images, as in the original figure
H_WEIGHTS = R / "runs/train/joint_dce_yolov8n_ultra/weights/best.pt"


def generate_comparison_grid(sample_ids=SAMPLES, output_path=R / "visual_enhancement_comparison.png",
                             device="cpu", dpi=150):
    dce_frozen = DeepEnhancerWrapper("zero-dce", weights_path=str(R / "weights/zero_dce.pth"), device=device)
    if not H_WEIGHTS.exists():
        raise FileNotFoundError(f"Exp H weights missing: {H_WEIGHTS}")
    dce_joint = DeepEnhancerWrapper("zero-dce", device=device)
    dce_joint.model.load_state_dict(YOLO(str(H_WEIGHTS)).model.dce.state_dict())

    col_titles = ["1. Raw (original)", "2. CLAHE", "3. Zero-DCE (pre-trained, frozen)",
                  "4. Zero-DCE after joint training (Exp H)"]
    fig, axes = plt.subplots(len(sample_ids), 4, figsize=(18, 5 * len(sample_ids)), dpi=dpi)
    axes = np.atleast_2d(axes)
    for row, fname in enumerate(sample_ids):
        bgr = cv2.imread(str(R / "data/processed/yolo_format/images/test" / fname))
        clahe = cv2.imread(str(R / "data/processed/ExDark_CLAHE/images/test" / fname))
        if bgr is None or clahe is None:
            raise FileNotFoundError(fname)
        images = [bgr, clahe, dce_frozen.enhance_image(bgr), dce_joint.enhance_image(bgr)]
        for col, im in enumerate(images):
            ax = axes[row, col]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if row == 0:
                ax.set_title(col_titles[col], fontsize=13, fontweight="bold", pad=10)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[Visualizer] Saved comparative grid to {output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    generate_comparison_grid(device=a.device)
