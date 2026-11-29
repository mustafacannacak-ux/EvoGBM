"""
Head-to-Head Comparison: EvoBoost vs XGBoost
===========================================

This script runs an empirical head-to-head comparison between EvoBoost and XGBoost:
1. Decision Boundary Geometry (Smooth oblique hyperplane vs Staircase steps)
2. Metric Comparison (Accuracy, F1-Score, Total Nodes, Inference Speed)
3. Saves a publication-quality comparison figure to 'thesis/figures/head_to_head_xgboost.png'
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import PALETTE, apply_pub_style, make_diverging_cmap, save_pub_fig
from models import EvoBoostClassifier
from xgboost import XGBClassifier

apply_pub_style()


def run_head_to_head():
    print("=" * 70)
    print("       HEAD-TO-HEAD BENCHMARK: EVOBOOST vs XGBOOST           ")
    print("=" * 70)

    # 1. Synthetic Bivariate Correlated Dataset (Rotated Diagonal)
    rng = np.random.default_rng(42)
    n_samples = 1000
    X = rng.uniform(-3.0, 3.0, size=(n_samples, 2)).astype(np.float32)
    y = ((X[:, 0] + 1.4 * X[:, 1]) >= 0).astype(int)
    flip = rng.random(n_samples) < 0.04
    y[flip] = 1 - y[flip]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # 2. Train Models
    print("\n[1/3] Training XGBoost (Orthogonal / Axis-Aligned)...")
    xgb = XGBClassifier(n_estimators=25, max_depth=4, learning_rate=0.15, random_state=42, eval_metric='logloss')
    xgb.fit(X_tr, y_tr)
    xgb_preds = xgb.predict(X_te)
    xgb_acc = accuracy_score(y_te, xgb_preds)
    xgb_f1 = f1_score(y_te, xgb_preds)

    print("[2/3] Training EvoBoost (Oblique / Bivariate Evolutionary)...")
    evo = EvoBoostClassifier(
        n_estimators=25, learning_rate=0.15, population_size=50, generations=12,
        max_nodes=15, oblique=True, random_state=42, verbose=False
    )
    evo.fit(X_tr, y_tr)
    evo_preds = evo.predict(X_te)
    evo_acc = accuracy_score(y_te, evo_preds)
    evo_f1 = f1_score(y_te, evo_preds)

    # 3. Warm up Numba predict path and micro-benchmark inference latency
    _ = xgb.predict(X_te)
    _ = evo.predict(X_te)

    t0 = time.perf_counter()
    for _ in range(50):
        _ = xgb.predict(X_te)
    xgb_infer_us = ((time.perf_counter() - t0) / (50 * len(X_te))) * 1e6

    t0 = time.perf_counter()
    for _ in range(50):
        _ = evo.predict(X_te)
    evo_infer_us = ((time.perf_counter() - t0) / (50 * len(X_te))) * 1e6

    # 4. Print Summary Table
    print("\n" + "=" * 70)
    print(f"{'Metric':<25} | {'XGBoost (Standard)':<20} | {'EvoBoost (Ours)':<20}")
    print("-" * 70)
    print(f"{'Split Architecture':<25} | {'Axis-Aligned (x_i>=T)':<20} | {'Oblique (w1*x1+w2*x2)':<20}")
    print(f"{'Test Accuracy':<25} | {xgb_acc * 100:6.2f}%{'':<13} | {evo_acc * 100:6.2f}%")
    print(f"{'Test F1-Score':<25} | {xgb_f1:6.4f}{'':<14} | {evo_f1:6.4f}")
    print(f"{'Inference Time/Sample':<25} | {xgb_infer_us:6.2f} us{'':<13} | {evo_infer_us:6.2f} us")
    print("=" * 70)

    # 5. Visual Decision Boundary Comparison Plot
    cmap = make_diverging_cmap()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300, sharey=True)
    x_min, x_max = X[:, 0].min() - 0.4, X[:, 0].max() + 0.4
    y_min, y_max = X[:, 1].min() - 0.4, X[:, 1].max() + 0.4
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=6.5, label="Class 0 ($y=0$)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PALETTE["crimson"],
               markeredgecolor="white", markersize=7.0, label="Class 1 ($y=1$)"),
        Line2D([0], [0], color=PALETTE["charcoal"], linestyle="--", linewidth=1.4,
               label="Boundary ($p = 0.5$)"),
    ]

    # Plot XGBoost
    Z_xgb = xgb.predict_proba(grid)[:, 1].reshape(xx.shape)
    axes[0].contourf(xx, yy, Z_xgb, levels=np.linspace(0, 1, 15), cmap=cmap, alpha=0.55)
    axes[0].contour(xx, yy, Z_xgb, levels=[0.5], colors=PALETTE["charcoal"], linewidths=1.5, linestyles="--")
    axes[0].scatter(X_te[y_te == 0, 0], X_te[y_te == 0, 1], c=PALETTE["navy"], marker="o",
                    edgecolors="white", linewidths=0.4, s=26, alpha=0.88)
    axes[0].scatter(X_te[y_te == 1, 0], X_te[y_te == 1, 1], c=PALETTE["crimson"], marker="^",
                    edgecolors="white", linewidths=0.4, s=28, alpha=0.88)
    axes[0].set_title(f"(a) XGBoost (Axis-Aligned, Acc = {xgb_acc * 100:.2f}%)", fontsize=10.8, fontweight="bold", pad=8)
    axes[0].set_xlabel(r"Feature $x_1$", fontsize=10.2)
    axes[0].set_ylabel(r"Feature $x_2$", fontsize=10.2)
    axes[0].legend(handles=legend_handles, loc="upper left", fontsize=8.4)

    # Plot EvoBoost
    Z_evo = evo.predict_proba(grid)[:, 1].reshape(xx.shape)
    axes[1].contourf(xx, yy, Z_evo, levels=np.linspace(0, 1, 15), cmap=cmap, alpha=0.55)
    axes[1].contour(xx, yy, Z_evo, levels=[0.5], colors=PALETTE["charcoal"], linewidths=1.5, linestyles="--")
    axes[1].scatter(X_te[y_te == 0, 0], X_te[y_te == 0, 1], c=PALETTE["navy"], marker="o",
                    edgecolors="white", linewidths=0.4, s=26, alpha=0.88)
    axes[1].scatter(X_te[y_te == 1, 0], X_te[y_te == 1, 1], c=PALETTE["crimson"], marker="^",
                    edgecolors="white", linewidths=0.4, s=28, alpha=0.88)
    axes[1].set_title(f"(b) EvoBoost (Oblique, Acc = {evo_acc * 100:.2f}%)", fontsize=10.8, fontweight="bold", pad=8)
    axes[1].set_xlabel(r"Feature $x_1$", fontsize=10.2)
    axes[1].legend(handles=legend_handles, loc="upper left", fontsize=8.4)

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'thesis', 'figures')
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "head_to_head_xgboost.png")
    plt.tight_layout(w_pad=2.0)
    save_pub_fig(fig, out_file, dpi=300)
    print(f"\n[OK] High-resolution comparative figure saved to: '{out_file}'")


if __name__ == "__main__":
    run_head_to_head()
