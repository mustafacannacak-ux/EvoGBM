---
title: EvoGBM — Evolutionary Oblique Gradient Boosting Machine
hide:
  - navigation
  - toc
---

<div class="evogbm-hero">
  <img src="assets/evogbm_icon.png" alt="EvoGBM Icon" class="evogbm-hero-badge-icon" />
  <div class="evogbm-hero-body">
    <span class="evogbm-hero-pill">v0.1.1 Beta &middot; MIT License &middot; Python 3.10+</span>
    <h1>EvoGBM</h1>
    <p class="evogbm-hero-subtitle">
      Scikit-learn compatible gradient boosting that evolves shallow bivariate oblique
      split hyperplanes on the unit circle&nbsp;\(\mathbb{S}^1\) while solving terminal
      leaf weights analytically via a second-order Taylor surrogate.
    </p>
    <div class="evogbm-hero-actions">
      <a class="evogbm-btn-primary" href="installation/">Get Started</a>
      <a class="evogbm-btn-secondary" href="api/estimators/">API Reference</a>
      <span class="evogbm-install-cmd">pip install evogbm</span>
    </div>
  </div>
</div>

<div class="evogbm-stats">
  <div class="evogbm-stat-card">
    <div class="evogbm-stat-value">30</div>
    <div class="evogbm-stat-label">Tabular Benchmarks (504 Features)</div>
  </div>
  <div class="evogbm-stat-card">
    <div class="evogbm-stat-value">#1 Rank</div>
    <div class="evogbm-stat-label">Multi-Class &amp; Regression Suites</div>
  </div>
  <div class="evogbm-stat-card">
    <div class="evogbm-stat-value">0.22 &micro;s</div>
    <div class="evogbm-stat-label">Packed CPU Inference / Sample</div>
  </div>
  <div class="evogbm-stat-card">
    <div class="evogbm-stat-value">ANSI C99</div>
    <div class="evogbm-stat-label">Zero-Dependency Model Export</div>
  </div>
</div>

## Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = EvoGBMClassifier(
    n_estimators=30,
    learning_rate=0.10,
    oblique=True,
    random_state=42,
)
model.fit(X_tr, y_tr)
auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
print(f"ROC-AUC: {auc:.4f}")
```

## Key Capabilities

<div class="grid cards" markdown>

-   :material-compass-rose:{ .lg .middle } **Bivariate Oblique Splits**

    ---

    Each internal node projects at most two standardized features via a
    unit-circle angle \(\phi_k \in (-\pi, \pi]\), while
    `ObliqueToggleMutation` reverts to axis-aligned cuts whenever orthogonal
    splits suffice.

-   :material-sigma:{ .lg .middle } **Analytic Taylor Leaf Weights**

    ---

    Continuous leaf outputs are excluded from genetic mutation and solved
    deterministically as \(w_j^* = -G_j / (H_j + \lambda)\) under a
    reachable-leaf complexity penalty.

-   :material-table-column:{ .lg .middle } **Native Categoricals & NaN**

    ---

    `EvoTargetEncoder` combines fold-local ordered target statistics, evolved
    per-node smoothing, and \(C\)-channel one-vs-rest encoding for multi-class
    tasks, plus IEEE-754 `NaN` routing bits.

-   :material-lightning-bolt:{ .lg .middle } **Fused Numba JIT & Determinism**

    ---

    Selection, crossover, and six specialized mutations execute in compiled
    contiguous Structure-of-Arrays kernels with bit-exact reproducibility via
    `random_state`.

-   :material-tune-variant:{ .lg .middle } **Flexible Boosting Modes**

    ---

    Supports binary, multi-class Softmax, continuous regression, DART dropout
    (`booster="dart"`), GOSS subsampling (`goss=True`), early stopping, and
    custom differentiable objectives.

-   :material-code-braces:{ .lg .middle } **Explainability & C99 Export**

    ---

    Accumulates zero-overhead Oblique Structural Gain (`feature_importances_`)
    aligned with permutation SHAP, and exports numerical ensembles to
    standalone ANSI C99 via `to_c_code()`.

</div>

## Explore Further

<div class="grid cards" markdown>

-   **Guide & Tutorials**

    ---

    Install via `pip`, train mixed-type models, enable DART/GOSS, and export
    standalone C99 code.

    [:octicons-arrow-right-24: Installation](installation.md) &nbsp;&middot;&nbsp;
    [:octicons-arrow-right-24: Quickstart](user-guide/quickstart.md)

-   **Theory & 30-Dataset Study**

    ---

    Review the five-stage bilevel formulation and full 5-fold CV benchmark
    comparisons against CART, XGBoost, LightGBM, and CatBoost.

    [:octicons-arrow-right-24: Theory](theory.md) &nbsp;&middot;&nbsp;
    [:octicons-arrow-right-24: Benchmarks](benchmarks.md)

-   **Complete API Reference**

    ---

    Auto-generated parameter tables, return types, attributes, and usage
    examples for all estimators, encoder, and loss classes.

    [:octicons-arrow-right-24: Estimators](api/estimators.md) &nbsp;&middot;&nbsp;
    [:octicons-arrow-right-24: Encoder & Losses](api/encoder-and-losses.md)

</div>
