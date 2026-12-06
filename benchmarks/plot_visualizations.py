"""
GenBoost Decision Boundaries and Feature Importance Visualizer
==============================================================

Generates upright portrait A4 300 DPI figures:
1. 'thesis/figures/decision_boundaries.png': 4x2 Portrait Grid comparing
   CART, XGBoost, GenBoost Axis, and GenBoost Oblique on Rotated Diagonal & XOR.
2. 'thesis/figures/feature_importance.png': Gain-based oblique feature importances for WDBC.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import PALETTE, apply_pub_style, despine, make_diverging_cmap, save_pub_fig
from genboost import GenBoostClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer

apply_pub_style()


def generate_rotated_data(n_samples=600, noise=0.05, random_state=42):
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2.5, 2.5, size=(n_samples, 2)).astype(np.float32)
    y = ((X[:, 0] + 1.5 * X[:, 1]) > 0).astype(int)
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y


def generate_xor_data(n_samples=600, noise=0.05, random_state=42):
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
        ("Rotated Diagonal ($x_1 + 1.5x_2 > 0$)", generate_rotated_data()),
        ("Non-Linear XOR ($x_1 x_2 > 0$)", generate_xor_data())
    ]

    model_factories = [
        ("CART (Depth 4)", lambda: DecisionTreeClassifier(max_depth=4, random_state=42)),
        ("XGBoost (M=25, Depth 4)", lambda: XGBClassifier(n_estimators=25, max_depth=4, learning_rate=0.15, random_state=42, eval_metric='logloss')),
        ("GenBoost Axis (M=25, D=3)", lambda: GenBoostClassifier(n_estimators=25, learning_rate=0.15, population_size=50, generations=12, max_nodes=15, oblique=False, random_state=42, verbose=False)),
        ("GenBoost Oblique (M=25, D=3)", lambda: GenBoostClassifier(n_estimators=25, learning_rate=0.15, population_size=50, generations=12, max_nodes=15, oblique=True, random_state=42, verbose=False))
    ]

    cmap = make_diverging_cmap()
    # Upright portrait 4 rows (models) x 2 cols (datasets) for A4 readability
    fig, axes = plt.subplots(len(model_factories), len(datasets), figsize=(8.0, 10.6), dpi=300, sharex=True, sharey=True)
    plt.subplots_adjust(wspace=0.14, hspace=0.28, top=0.93, bottom=0.08, left=0.12, right=0.97)

    for col_idx, (d_name, (X, y)) in enumerate(datasets):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        x_min, x_max = X[:, 0].min() - 0.35, X[:, 0].max() + 0.35
        y_min, y_max = X[:, 1].min() - 0.35, X[:, 1].max() + 0.35
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
        grid_points = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)

        for row_idx, (m_name, model_fn) in enumerate(model_factories):
            ax = axes[row_idx, col_idx]
            model = model_fn()
            model.fit(X_tr, y_tr)
            test_acc = accuracy_score(y_te, model.predict(X_te)) * 100.0
            print(f"[DB] {d_name[:16]:16s} | {m_name:28s} -> Test Acc = {test_acc:.1f}%")

            if hasattr(model, "predict_proba"):
                Z = model.predict_proba(grid_points)[:, 1]
            else:
                Z = model.predict(grid_points).astype(float)
            Z = Z.reshape(xx.shape)

            ax.contourf(xx, yy, Z, levels=np.linspace(0, 1, 13), cmap=cmap, alpha=0.55)
            ax.contour(xx, yy, Z, levels=[0.5], colors=PALETTE["charcoal"], linewidths=1.4, linestyles="--")

            ax.scatter(
                X_te[y_te == 0, 0], X_te[y_te == 0, 1], c=PALETTE["navy"], marker="o",
                edgecolors="white", linewidths=0.4, s=24, alpha=0.88
            )
            ax.scatter(
                X_te[y_te == 1, 0], X_te[y_te == 1, 1], c=PALETTE["crimson"], marker="^",
                edgecolors="white", linewidths=0.4, s=26, alpha=0.88
            )

            panel_letter = chr(ord('a') + row_idx * 2 + col_idx)
            ax.set_title(f"({panel_letter}) {d_name.split(' (')[0]} — Acc: {test_acc:.1f}%", fontsize=10.0, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"{m_name}\nFeature $x_2$", fontsize=9.8, fontweight="bold", labelpad=6)
            if row_idx == len(model_factories) - 1:
                ax.set_xlabel(r"Feature $x_1$", fontsize=10.2)

            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])
            ax.tick_params(labelsize=9.2)

    axes[0, 0].text(0.5, 1.22, r"Rotated Diagonal ($x_1 + 1.5x_2 > 0$)", transform=axes[0, 0].transAxes,
                    ha="center", va="bottom", fontsize=11.4, fontweight="bold", color=PALETTE["navy"])
    axes[0, 1].text(0.5, 1.22, r"Non-Linear XOR ($x_1 x_2 > 0$)", transform=axes[0, 1].transAxes,
                    ha="center", va="bottom", fontsize=11.4, fontweight="bold", color=PALETTE["navy"])

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=6.8, label="Test Class 0 ($y=0$)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PALETTE["crimson"],
               markeredgecolor="white", markersize=7.2, label="Test Class 1 ($y=1$)"),
        Line2D([0], [0], color=PALETTE["charcoal"], linestyle="--", linewidth=1.5,
               label="Decision Boundary ($p = 0.5$)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        bbox_to_anchor=(0.54, 0.012), fontsize=9.8, frameon=True
    )

    save_path = os.path.join(fig_dir, "decision_boundaries.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Upright 4x2 Decision boundaries figure saved: {save_path}")


if __name__ == "__main__":
    plot_decision_boundaries()
