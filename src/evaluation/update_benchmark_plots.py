"""
Regenerates runs/benchmark_summary.csv and the Pareto plots from runs/benchmark/*.json.

The previous version of this file added a hand-typed Exp G row. All numbers now come
from src/evaluation/run_test_benchmark.py; this script only rebuilds the table and plot.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.benchmark_summary import build_summary

if __name__ == "__main__":
    build_summary()
