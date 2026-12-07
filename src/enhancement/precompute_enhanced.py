"""
Offline Pre-generation and Caching of Enhanced Datasets.
Pre-enhances datasets (Raw -> Zero-DCE, CLAHE, Retinex, Gamma)
and saves them into separate directories so training runs at native GPU speed
without on-the-fly enhancement overhead or GPU thrashing.
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import yaml
from tqdm import tqdm

from src.enhancement.traditional import enhance_traditional
from src.enhancement.deep_enhancers import DeepEnhancerWrapper

def precompute_enhanced_dataset(
    source_dir: str = None,
    output_dir: str = None,
    method: str = "zero-dce",
    batch_device: str = "cuda"
):
    if source_dir is None:
        source_dir = str((PROJECT_ROOT / "data" / "processed" / "yolo_format").resolve())
    if output_dir is None:
        output_dir = str((PROJECT_ROOT / "data" / "processed" / f"ExDark_{method.upper()}").resolve())
    """
    Reads images from source_dir (train/val/test), applies the specified enhancer,
    and writes to output_dir while linking/copying existing YOLO label files.
    """
    src_path = Path(source_dir)
    out_path = Path(output_dir)
    method = method.lower()

    if not (src_path / "images").exists():
        print(f"[Pre-generation] Error: Source images directory not found at {src_path / 'images'}")
        return

    print(f"[Pre-generation] Initializing {method.upper()} enhancer...")
    deep_enhancer = None
    if method in ["zero-dce", "zerodce"]:
        deep_enhancer = DeepEnhancerWrapper(model_name="zero-dce", device=batch_device)

    # Prepare directories for images and labels
    for split in ["train", "val", "test"]:
        src_split_img = src_path / "images" / split
        src_split_lbl = src_path / "labels" / split
        
        out_split_img = out_path / "images" / split
        out_split_lbl = out_path / "labels" / split

        out_split_img.mkdir(parents=True, exist_ok=True)
        out_split_lbl.mkdir(parents=True, exist_ok=True)

        # 1. Copy or link label files (labels remain identical!)
        if src_split_lbl.exists():
            label_files = list(src_split_lbl.glob("*.txt"))
            for lbl in label_files:
                target_lbl = out_split_lbl / lbl.name
                if not target_lbl.exists():
                    try:
                        os.link(str(lbl), str(target_lbl))
                    except Exception:
                        shutil.copy2(lbl, target_lbl)

        # 2. Process and enhance images
        if not src_split_img.exists():
            continue

        # one pass, case-insensitive (separate *.jpg / *.JPG globs list files twice on Windows)
        img_files = sorted(p for p in src_split_img.iterdir()
                           if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))

        print(f"[Pre-generation] Enhancing {len(img_files)} images for split: '{split}' using {method}...")

        for img_p in tqdm(img_files, desc=f"{split} - {method}"):
            target_img_p = out_split_img / img_p.name
            if target_img_p.exists():
                continue

            img = cv2.imread(str(img_p))
            if img is None:
                continue

            # Apply enhancement
            if deep_enhancer is not None:
                enhanced_img = deep_enhancer.enhance_image(img)
            elif method in ["clahe", "gamma", "retinex"]:
                enhanced_img = enhance_traditional(img, method=method)
            else:
                enhanced_img = img

            cv2.imwrite(str(target_img_p), enhanced_img)

    # 3. Create dedicated data.yaml for this enhanced variant
    src_yaml = src_path / "data.yaml"
    if src_yaml.exists():
        with open(src_yaml, "r") as f:
            cfg = yaml.safe_load(f)
        cfg["path"] = str(out_path.resolve()).replace("\\", "/")
        out_yaml = out_path / "data.yaml"
        with open(out_yaml, "w") as f:
            yaml.dump(cfg, f, sort_keys=False)
        print(f"[Pre-generation] Generated {out_yaml}")

    print(f"[Pre-generation] Successfully cached enhanced dataset at: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-generate enhanced low-light dataset")
    parser.add_argument("--source", type=str, default=None, help="Source YOLO dataset directory")
    parser.add_argument("--output", type=str, default=None, help="Output directory for enhanced dataset")
    parser.add_argument("--method", type=str, default="zero-dce", choices=["zero-dce", "clahe", "gamma", "retinex"])
    args = parser.parse_args()

    precompute_enhanced_dataset(source_dir=args.source, output_dir=args.output, method=args.method)
