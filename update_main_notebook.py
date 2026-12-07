"""
Script to update main.ipynb with all modern project cells:
- RT-DETR-X training and evaluation
- Task-Driven Joint Fine-Tuning
- Weighted Boxes Fusion (WBF) ensemble
- Live training progress monitor
- Master benchmark summary table display
- Interactive Pareto frontier display
- Visual and detection comparison display
"""

import json
from pathlib import Path

nb_path = Path("main.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Keep the first 11 cells (0 to 10) which cover environment, dataset setup, and enhancement
base_cells = nb["cells"][:11]

new_cells = [
    # Section 5: Deep Detectors
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Object Detection Training: CNNs vs. Vision Transformers\n",
            "This section provides training routines for:\n",
            "- **YOLOv8n**: Lightweight CNN Baseline (3.0M params)\n",
            "- **YOLOv11-x**: Large Spatial Attention CNN with Domain Augmentation (56.9M params)\n",
            "- **RT-DETR-L**: Real-Time Vision Transformer (32.9M params)\n",
            "- **RT-DETR-X**: Extra Large Vision Transformer (67.5M params)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from ultralytics import YOLO, RTDETR\n",
            "\n",
            "# Example 1: Train or evaluate RT-DETR-L\n",
            "# rtdetr_l = RTDETR('rtdetr-l.pt')\n",
            "# rtdetr_l.train(data='data/processed/yolo_format/data.yaml', epochs=15, batch=8, imgsz=640, name='rtdetr_raw_experiment')\n",
            "\n",
            "# Example 2: Train or evaluate RT-DETR-X (Recommended by Advisor)\n",
            "# rtdetr_x = RTDETR('rtdetr-x.pt')\n",
            "# rtdetr_x.train(data='data/processed/yolo_format/data.yaml', epochs=15, batch=8, imgsz=640, name='rtdetr_x_raw_experiment')\n",
            "\n",
            "# Evaluate trained RT-DETR-L on test split\n",
            "model = RTDETR('runs/train/rtdetr_raw_experiment/weights/best.pt')\n",
            "metrics = model.val(data='data/processed/yolo_format/data.yaml', split='test', imgsz=640)\n",
            "print(f'RT-DETR-L Test mAP@50: {metrics.box.map50*100:.2f}% | mAP@50:95: {metrics.box.map*100:.2f}%')"
        ]
    },
    # Section 6: Task-Driven Joint Fine-Tuning
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Task-Driven Joint Fine-Tuning (Exp L)\n",
            "Couples Zero-DCE (`DCENet`) and `YOLOv8n` end-to-end. The detection loss gradients backpropagate directly into curve parameter estimation, teaching the enhancer to optimize machine feature contrast instead of human visual appeal."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.detection.evaluate_joint import evaluate_joint_model\n",
            "\n",
            "# Evaluate the trained Task-Driven Joint Model on the test set\n",
            "joint_metrics = evaluate_joint_model(\n",
            "    joint_weights='runs/train/joint_zerodce_yolov8n/weights/best.pt',\n",
            "    split='test'\n",
            ")\n",
            "print(f\"Joint Model Test mAP@50: {joint_metrics['map50']*100:.2f}% | Latency: {joint_metrics['latency_ms']:.2f} ms | FPS: {joint_metrics['fps']:.1f}\")"
        ]
    },
    # Section 7: Multi-Paradigm Ensemble (WBF)
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Test-Time Multi-Paradigm Model Ensembling (Weighted Boxes Fusion - WBF)\n",
            "Combines global self-attention predictions from **RT-DETR-L** with spatial local representations from **YOLOv11-x** using Weighted Boxes Fusion (WBF)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.detection.evaluate_ensemble import run_wbf_ensemble\n",
            "\n",
            "# Run WBF Ensemble across test set\n",
            "ensemble_res = run_wbf_ensemble(\n",
            "    rtdetr_weights='runs/train/rtdetr_raw_experiment/weights/best.pt',\n",
            "    yolo_weights='runs/train/yolo11x_lowlight_aug-2/weights/best.pt',\n",
            "    weights_list=[1.5, 1.0],  # Give higher weight to Transformer self-attention\n",
            "    iou_thr=0.60\n",
            ")\n",
            "print(f\"WBF Ensemble mAP@50: {ensemble_res['map50']*100:.2f}% | mAP@50:95: {ensemble_res['map50_95']*100:.2f}%\")"
        ]
    },
    # Section 8: Live Training Progress & Benchmark Table
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Live Training Monitor & Master Benchmark Table\n",
            "Check live training progress and view the master comparison across all models on the ExDark test set."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "from IPython.display import display\n",
            "\n",
            "# Load and display master benchmark summary table\n",
            "summary_df = pd.read_csv('runs/benchmark_summary.csv')\n",
            "display(summary_df.style.highlight_max(subset=['map50', 'map50_95', 'fps'], color='#D4EFDF')\n",
            "                     .highlight_min(subset=['latency_ms', 'peak_vram_mb'], color='#FCF3CF'))"
        ]
    },
    # Section 9: Empirical Pareto Frontier
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. Multi-Model Empirical Pareto Frontier\n",
            "Visualizes pipeline latency (ms) vs. detection accuracy (mAP@50) to determine optimal operating points under real-time constraints (30 FPS / 33.3 ms)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from IPython.display import Image, display\n",
            "\n",
            "# Display the Pareto Frontier plot\n",
            "display(Image(filename='pareto_frontier.png', width=900))"
        ]
    },
    # Section 10: Qualitative Image & Detection Comparison
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 10. Qualitative Visual & Object Detection Comparison\n",
            "Inspect how images change visually vs. how detectors perform across:\n",
            "1. Raw Dark\n",
            "2. Traditional CLAHE\n",
            "3. Deep Zero-DCE (Visual Appeal)\n",
            "4. Task-Driven Joint DCE (Machine Perception)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from IPython.display import Image, display\n",
            "\n",
            "print('=== 1. Visual Enhancement Comparison ===')\n",
            "display(Image(filename='visual_enhancement_comparison.png', width=1000))\n",
            "\n",
            "print('=== 2. Detection Bounding Box & Confidence Comparison ===')\n",
            "display(Image(filename='detection_comparison.png', width=1000))"
        ]
    }
]

nb["cells"] = base_cells + new_cells

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Successfully updated main.ipynb with all modern sections and executable cells!")

