"""
EvoBoost Decision Boundaries and Feature Importance Visualizer
==============================================================

Generates high-resolution publication-quality figures:
1. 'thesis/figures/decision_boundaries.png': Decision boundaries for CART vs XGBoost vs EvoBoost Oblique.
2. 'thesis/figures/feature_importance.png': Gain-based oblique feature importances for Breast Cancer.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import PALETTE, apply_pub_style, despine, make_diverging_cmap, save_pub_fig
from models import EvoBoostClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer

apply_pub_style()


def generate_rotated_data(n_samples=600, noise=0.05, random_state=42):
    """Generates synthetic 2D data with an oblique tilted linear decision boundary."""
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2.5, 2.5, size=(n_samples, 2)).astype(np.float32)
    y = ((X[:, 0] + 1.5 * X[:, 1]) > 0).astype(int)
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y


def generate_xor_data(n_samples=600, noise=0.05, random_state=42):
    """Generates synthetic 2D non-linear XOR boundary dataset."""
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2.5, 2.5, size=(n_samples, 2)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y


def plot_decision_boundaries():
    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'thesis', 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    datasets = [
        ("Rotated Diagonal\n" + r"($x_1 + 1.5x_2 > 0$)", generate_rotated_data()),
        ("Non-Linear XOR\n" + r"($x_1 x_2 > 0$)", generate_xor_data())
    ]

    model_factories = [
        ("CART", lambda: DecisionTreeClassifier(max_depth=4, random_state=42)),
        ("XGBoost (Axis-Aligned)", lambda: XGBClassifier(n_estimators=20, max_depth=3, learning_rate=0.15, random_state=42, eval_metric='logloss')),
        ("EvoBoost (Axis-Aligned)", lambda: EvoBoostClassifier(n_estimators=15, population_size=50, generations=12, max_nodes=15, oblique=False, random_state=42, verbose=False)),
        ("EvoBoost (Oblique)", lambda: EvoBoostClassifier(n_estimators=15, population_size=50, generations=12, max_nodes=15, oblique=True, random_state=42, verbose=False))
    ]

    cmap = make_diverging_cmap()
    fig, axes = plt.subplots(len(datasets), len(model_factories), figsize=(14.4, 7.0), dpi=300, sharex=True, sharey=True)
    plt.subplots_adjust(wspace=0.14, hspace=0.18, bottom=0.12)

    for row_idx, (d_name, (X, y)) in enumerate(datasets):
        x_min, x_max = X[:, 0].min() - 0.35, X[:, 0].max() + 0.35
        y_min, y_max = X[:, 1].min() - 0.35, X[:, 1].max() + 0.35
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
        grid_points = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)

        for col_idx, (m_name, model_fn) in enumerate(model_factories):
            ax = axes[row_idx, col_idx]
            model = model_fn()
            model.fit(X, y)

            if hasattr(model, "predict_proba"):
                Z = model.predict_proba(grid_points)[:, 1]
            else:
                Z = model.predict(grid_points).astype(float)

            Z = Z.reshape(xx.shape)

            ax.contourf(xx, yy, Z, levels=np.linspace(0, 1, 13), cmap=cmap, alpha=0.55)
            ax.contour(xx, yy, Z, levels=[0.5], colors=PALETTE["charcoal"], linewidths=1.3, linestyles="--")

            ax.scatter(
                X[y == 0, 0], X[y == 0, 1], c=PALETTE["navy"], marker="o",
                edgecolors="white", linewidths=0.35, s=16, alpha=0.85
            )
            ax.scatter(
                X[y == 1, 0], X[y == 1, 1], c=PALETTE["crimson"], marker="^",
                edgecolors="white", linewidths=0.35, s=18, alpha=0.85
            )

            if row_idx == 0:
                ax.set_title(m_name, fontsize=10.8, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(d_name, fontsize=10.0, fontweight="bold", labelpad=8)
            if row_idx == len(datasets) - 1:
                ax.set_xlabel(r"Feature $x_1$", fontsize=9.8)

            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=6.5, label="Class 0 ($y=0$)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PALETTE["crimson"],
               markeredgecolor="white", markersize=7.0, label="Class 1 ($y=1$)"),
        Line2D([0], [0], color=PALETTE["charcoal"], linestyle="--", linewidth=1.4,
               label="Decision Boundary ($p = 0.5$)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, 0.01), fontsize=9.5, frameon=True
    )

    save_path = os.path.join(fig_dir, "decision_boundaries.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Decision boundaries figure saved: {save_path}")


def plot_feature_importances():
    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'thesis', 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    cancer = load_breast_cancer()
    X, y = cancer.data, cancer.target
    feature_names = cancer.feature_names

    clf = EvoBoostClassifier(
        n_estimators=25, learning_rate=0.15, population_size=60, generations=15,
        max_nodes=15, oblique=True, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbose=False
    )
    clf.fit(X, y)
    importances = clf.feature_importances_

    top_indices = np.argsort(importances)[::-1][:10]
    top_names = [feature_names[i] for i in top_indices][::-1]
    top_scores = importances[top_indices][::-1]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=300)
    despine(ax)
    bars = ax.barh(top_names, top_scores, color=PALETTE["navy"], edgecolor=PALETTE["charcoal"], linewidth=0.6, alpha=0.88)
    ax.set_xlabel(r"Normalized Oblique Structural Gain ($\mathcal{I}_f$)", fontsize=10.0)
    ax.grid(axis="x")

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5, color=PALETTE["charcoal"])

    plt.tight_layout()
    save_path = os.path.join(fig_dir, "feature_importance.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Feature importance figure saved: {save_path}")


if __name__ == "__main__":
    plot_decision_boundaries()
    plot_feature_importances()
