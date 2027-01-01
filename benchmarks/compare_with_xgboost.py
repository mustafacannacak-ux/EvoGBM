"""
Head-to-Head Comparison: EvoGBM vs XGBoost
===========================================

This script runs an empirical head-to-head comparison between EvoGBM and XGBoost:
1. Decision Boundary Geometry (Smooth oblique hyperplane vs Staircase steps)
2. Metric Comparison (Accuracy, F1-Score, Total Nodes, Inference Speed)
3. Saves the comparison figure to 'paper/generated/' as PDF and PNG
"""

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import TEXT_WIDTH, apply_pub_style, panel_label, plot_decision_regions, save_fig
from xgboost import XGBClassifier

from evogbm import EvoGBMClassifier

apply_pub_style()


def run_head_to_head():
    print("=" * 70)
    print("       HEAD-TO-HEAD BENCHMARK: EVOGBM vs XGBOOST           ")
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

    print("[2/3] Training EvoGBM (Oblique / Bivariate Evolutionary)...")
    gen = EvoGBMClassifier(
        n_estimators=25, learning_rate=0.15, population_size=50, generations=12,
        max_nodes=15, oblique=True, random_state=42, verbose=False
    )
    gen.fit(X_tr, y_tr)
    evogbm_preds = gen.predict(X_te)
    evogbm_acc = accuracy_score(y_te, evogbm_preds)
    evogbm_f1 = f1_score(y_te, evogbm_preds)

    # 3. Warm up Numba predict path and micro-benchmark inference latency
    _ = xgb.predict(X_te)
    _ = gen.predict(X_te)

    # Medians: single slow calls would dominate a mean at this time scale
    def latency_us(model, X_batch, repeats):
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model.predict(X_batch)
            times.append(time.perf_counter() - t0)
        return float(np.median(times)) / len(X_batch) * 1e6

    xgb_infer_us = latency_us(xgb, X_te, 400)
    evogbm_infer_us = latency_us(gen, X_te, 400)

    # Per-sample cost depends strongly on the batch size, so report larger ones too
    for n_rows in (10_000, 100_000):
        X_big = rng.uniform(-3.0, 3.0, size=(n_rows, 2)).astype(np.float32)
        print(f"Inference at {n_rows} rows: XGBoost {latency_us(xgb, X_big, 60):.3f} us/sample, "
              f"EvoGBM {latency_us(gen, X_big, 60):.3f} us/sample")

    # 4. Print Summary Table
    print("\n" + "=" * 70)
    print(f"{'Metric':<25} | {'XGBoost (Standard)':<20} | {'EvoGBM (Proposed)':<20}")
    print("-" * 70)
    print(f"{'Split Architecture':<25} | {'Axis-Aligned (x_i>=T)':<20} | {'Oblique (w1*x1+w2*x2)':<20}")
    print(f"{'Test Accuracy':<25} | {xgb_acc * 100:6.2f}%{'':<13} | {evogbm_acc * 100:6.2f}%")
    print(f"{'Test F1-Score':<25} | {xgb_f1:6.4f}{'':<14} | {evogbm_f1:6.4f}")
    print(f"{'Inference Time/Sample':<25} | {xgb_infer_us:6.2f} us{'':<13} | {evogbm_infer_us:6.2f} us")
    print("=" * 70)

    # 5. Decision regions with the held-out points
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), sharex=True, sharey=True, layout="constrained")
    limits = ((-3.1, 3.1), (-3.1, 3.1))
    for ax, model, label in (
        (axes[0], xgb, f"(a) XGBoost, {xgb_acc * 100:.2f}%"),
        (axes[1], gen, f"(b) EvoGBM, {evogbm_acc * 100:.2f}%"),
    ):
        plot_decision_regions(ax, lambda grid, m=model: m.predict_proba(grid)[:, 1], X_te, y_te, limits)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
        panel_label(ax, label)
    axes[0].set_ylabel("$x_2$")

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'paper', 'generated')
    for name in ("head_to_head.pdf", "head_to_head_xgboost.png"):
        save_fig(fig, os.path.join(out_dir, name))
    print(f"\n[OK] Figure saved to '{out_dir}'")


if __name__ == "__main__":
    run_head_to_head()
