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
| `src/evaluation/` | Test benchmark, seed study, external cross-validation, latency, Pareto analysis, figures, revision statistics (`revision_stats.py`) |
| `config/` | Dataset config and class mapping |
| `kaggle/` | Kaggle notebooks and their result files (`results_rev*.json`: revision experiments; `rev_out/`: run logs) |
| `dataset_splits/` | Split lists (random and official ExDark split) and corrected YOLO labels |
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

## Revision experiments (Kaggle)

`make_kaggle_revision_notebooks.py` builds the notebooks in `kaggle/` (labels, split lists and enhancer weights are
embedded). Each runs on a Kaggle T4 GPU with the public ExDark images (dataset `washingtongold/exdark-dataset`):

| Notebook | Experiments |
|---|---|
| `rev1_official_split_yolo11x50.ipynb` | Official ExDark split (YOLOv8n raw / Zero-DCE, 3 seeds; RT-DETR-L), YOLO11x 50 epochs |
| `rev2_cidnet.ipynb` | HVI-CIDNet (CVPR 2025) as frozen enhancer: YOLOv8n raw / HVI-CIDNet, 3 seeds; RT-DETR-L |
| `rev3a_rtdetr_seed1.ipynb`, `rev3b_rtdetr_seed1sci_seed2.ipynb` | RT-DETR-L with CLAHE, Zero-DCE, SCI, seeds 1 and 2 |
| `rev4_rtdetr_50ep.ipynb` | RT-DETR-L 50 epochs |

`python src/evaluation/revision_stats.py` computes the Welch, TOST and Holm statistics into `runs/revision/summary.json`.
