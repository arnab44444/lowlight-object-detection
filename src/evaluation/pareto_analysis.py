"""
Multi-Dimensional Pareto Optimization & Joint Utility Index (JUI) Engine.
Computes non-dominated Pareto frontiers and ranks pipelines for edge hardware.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def compute_jui(
    map50_95: float,
    perceptual_score: float,
    latency_ms: float,
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.01
) -> float:
    """
    Computes Joint Utility Index:
    JUI = alpha * Detection_mAP + beta * Perceptual_Score - gamma * Latency_ms
    """
    return alpha * (map50_95 * 100.0) + beta * perceptual_score - gamma * latency_ms

def identify_pareto_frontier(df: pd.DataFrame, x_col: str = "latency_ms", y_col: str = "map50_95") -> pd.DataFrame:
    """
    Finds Pareto optimal points (minimizing x_col while maximizing y_col).
    """
    sorted_df = df.sort_values(by=[x_col, y_col], ascending=[True, False]).copy()
    pareto_points = []
    max_y_seen = -1.0

    for idx, row in sorted_df.iterrows():
        if row[y_col] > max_y_seen:
            pareto_points.append(row)
            max_y_seen = row[y_col]

    return pd.DataFrame(pareto_points)

def plot_pareto_frontier(
    benchmark_df: pd.DataFrame,
    save_path: str = "pareto_frontier.png",
    show_plot: bool = False
):
    """
    Plots the Pareto frontier (mAP vs Latency) with bubble sizes representing peak VRAM.
    """
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6), dpi=300)

    pareto_df = identify_pareto_frontier(benchmark_df, "latency_ms", "map50_95")

    # Plot all configurations
    scatter = sns.scatterplot(
        data=benchmark_df,
        x="latency_ms",
        y="map50_95",
        hue="detector",
        style="enhancement",
        size="peak_vram_mb",
        sizes=(80, 400),
        alpha=0.85
    )

    # Plot Pareto line
    sorted_pareto = pareto_df.sort_values(by="latency_ms")
    plt.plot(sorted_pareto["latency_ms"], sorted_pareto["map50_95"], "r--", linewidth=2, label="Pareto Frontier")

    # Annotate points
    for _, row in benchmark_df.iterrows():
        plt.annotate(
            f"{row['enhancement']}+{row['detector']}",
            (row["latency_ms"] + 0.5, row["map50_95"]),
            fontsize=8,
            alpha=0.8
        )

    plt.title("Computational Pareto Frontier: Accuracy vs. Real-Time Latency", fontsize=14, fontweight="bold")
    plt.xlabel("End-to-End Latency (ms) [Lower is Better]", fontsize=12)
    plt.ylabel("Detection Accuracy (mAP@50:95) [Higher is Better]", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    print(f"[Pareto Engine] Saved Pareto plot to {save_path}")
    if show_plot:
        plt.show()
    plt.close()

