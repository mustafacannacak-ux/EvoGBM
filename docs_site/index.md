<p align="center">
  <img src="assets/evogbm_logo.png" alt="EvoGBM Logo" width="380">
</p>

# EvoGBM

**Evolutionary Oblique Gradient Boosting Machine with Second-Order Analytic Leaf Optimization.**

EvoGBM is a scikit-learn compatible gradient boosting library that pairs **non-greedy evolutionary search over bivariate oblique split hyperplanes** (\(\mathbf{w}_k^\top \mathbf{x} = \cos\phi_k \, x_{f_1} + \sin\phi_k \, x_{f_2} \ge \theta_k\)) with **closed-form second-order Taylor leaf weights** (\(w_j^* = -G_j / (H_j + \lambda)\)).

Instead of approximating correlated diagonal boundaries with deep axis-aligned staircases, EvoGBM evolves shallow Structure-of-Arrays (SoA) trees inside fused Numba parallel JIT kernels.

## Installation

```bash
pip install evogbm
```

See the [Installation](installation.md) guide for benchmark extras, development installs, and source installation from GitHub.

## 10-Line Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

model = EvoGBMClassifier(n_estimators=30, learning_rate=0.10, oblique=True, random_state=42)
model.fit(X_tr, y_tr)
print(f"ROC-AUC: {roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]):.4f}")
```

## Key Capabilities

- **Bivariate Oblique & Hybrid Splits (`oblique=True`):** Polar angle parameterization on \(\mathbb{S}^1\) avoids scale degeneracy while `ObliqueToggleMutation` prunes splits back to axis-aligned cuts whenever orthogonal rules suffice.
- **Closed-Form Second-Order Leaf Optimization:** Optimal terminal weights \(w_j^* = -G_j / (H_j + \lambda)\) are solved analytically at each generation under a reachable-leaf penalty \(-\gamma |\mathcal{T}_{\text{reach}}|\).
- **Native Categoricals & Missing Values:** Built-in `EvoTargetEncoder` with fold-local ordered target statistics, per-node evolved smoothing \(\alpha_k \in [0.5, 8.0]\), class-specific one-vs-rest channels for multi-class Softmax (\(C \ge 3\)), and IEEE-754 `NaN` routing bits.
- **Flexible Boosting Modes:** Binary, multi-class Softmax, continuous regression, DART dropout (`booster="dart"`), GOSS subsampling (`goss=True`), validation-based `early_stopping_rounds`, and custom differentiable objectives.
- **Interpretability & Deployment:** Zero-overhead Oblique Structural Gain (`feature_importances_`) aligned with permutation SHAP, plus standalone zero-dependency ANSI C99 export (`to_c_code()`).

## Links

- **PyPI:** [pypi.org/project/evogbm](https://pypi.org/project/evogbm/)
- **Source Code:** [github.com/mustafacannacak-ux/EvoGBM](https://github.com/mustafacannacak-ux/EvoGBM)
- **Project Showcase (EN/TR):** [mustafacannacak-ux.github.io/EvoGBM](https://mustafacannacak-ux.github.io/EvoGBM/)
- **License:** MIT
