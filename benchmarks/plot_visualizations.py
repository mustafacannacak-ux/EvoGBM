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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models import EvoBoostClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer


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
        ("Rotated Diagonal (x1 + 1.5*x2 > 0)", generate_rotated_data()),
        ("Non-Linear XOR Problem (x1 * x2 > 0)", generate_xor_data())
    ]

    model_factories = [
        ("CART (DecisionTree)", lambda: DecisionTreeClassifier(max_depth=4, random_state=42)),
        ("XGBoost (Axis-Aligned)", lambda: XGBClassifier(n_estimators=20, max_depth=3, learning_rate=0.15, random_state=42, eval_metric='logloss')),
        ("EvoBoost (Axis-Aligned)", lambda: EvoBoostClassifier(n_estimators=15, population_size=50, generations=12, max_nodes=15, oblique=False, random_state=42, verbose=False)),
        ("EvoBoost (OBLIQUE / Tilted)", lambda: EvoBoostClassifier(n_estimators=15, population_size=50, generations=12, max_nodes=15, oblique=True, random_state=42, verbose=False))
    ]

    fig, axes = plt.subplots(len(datasets), len(model_factories), figsize=(16, 8), dpi=150)
    plt.subplots_adjust(wspace=0.25, hspace=0.3)

    for row_idx, (d_name, (X, y)) in enumerate(datasets):
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150), np.linspace(y_min, y_max, 150))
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

            # Decision surface contour
            contour = ax.contourf(xx, yy, Z, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.7)
            ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=1.5, linestyles="--")

            # Sample scatter points
            ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#2166ac", edgecolors="k", s=25, alpha=0.8, label="Class 0")
            ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#b2182b", edgecolors="k", s=25, alpha=0.8, label="Class 1")

            ax.set_title(f"{m_name}", fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(d_name, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Decision Boundaries: CART vs XGBoost vs EvoBoost Oblique", fontsize=14, fontweight="bold", y=0.98)
    save_path = os.path.join(fig_dir, "decision_boundaries.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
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

    # Sort top 10 most influential features
    top_indices = np.argsort(importances)[::-1][:10]
    top_names = [feature_names[i] for i in top_indices][::-1]
    top_scores = importances[top_indices][::-1]

    plt.figure(figsize=(9, 5), dpi=150)
    bars = plt.barh(top_names, top_scores, color="#1f77b4", edgecolor="black", alpha=0.85)
    plt.xlabel("Relative Importance Score (Oblique Gain Importance)", fontsize=11, fontweight="bold")
    plt.title("EvoBoost Oblique Feature Importance (Breast Cancer Diagnostic)", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.7)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(fig_dir, "feature_importance.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Feature importance figure saved: {save_path}")


if __name__ == "__main__":
    plot_decision_boundaries()
    plot_feature_importances()
