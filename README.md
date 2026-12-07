# lowlight-object-detection

Object detection in low-light images on the ExDark dataset, comparing detectors
(YOLOv8n, YOLO11, RT-DETR-L/X) with and without low-light enhancement
(traditional methods, Zero-DCE, SCI) and joint enhancement–detection training.

## Repository layout

| Path | Contents |
|------|----------|
| `src/data/` | ExDark download, conversion to YOLO format, degradation, custom-data merge |
| `src/enhancement/` | Traditional and deep enhancers (Zero-DCE, SCI), precomputing enhanced images |
| `src/detection/` | Detector training, evaluation, ensembles, joint enhancement + detection |
| `src/evaluation/` | Test benchmark, seed study, external cross-validation, latency, Pareto analysis, figures |
| `config/` | Dataset config and class mapping |
| `kaggle/` | Kaggle notebooks and their result files |
| `weights/` | Small enhancer weights (Zero-DCE, SCI) |
| `runs/` | Benchmark and experiment results (JSON/CSV, plots); model checkpoints are not included |
| `analysis_figures/` | Figures used in the analysis |

## Setup

```bash
pip install -r requirements.txt
```

The ExDark dataset and the trained detector checkpoints (`*.pt`) are not stored in
this repository because of their size. Use `src/data/download_exdark.py` and
`src/data/convert_exdark.py` to prepare the data.
