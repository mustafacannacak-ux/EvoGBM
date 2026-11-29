# EvoBoost: Evolutionary Gradient Boosted Oblique Decision Trees

**English** | [Türkçe](README.tr.md) | [Documentation Website](https://mustafacannacak-ux.github.io/evo_boost/)

[![Python](https://img.shields.io/badge/Python-3.10%2B-1B4F72.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-117A65.svg)](LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/API-Scikit--Learn%20Compatible-2C3E50.svg)](https://scikit-learn.org/)
[![Numba JIT](https://img.shields.io/badge/Engine-Numba%20Parallel%20JIT-1B4F72.svg)](https://numba.pydata.org/)
[![Benchmarks](https://img.shields.io/badge/Validation-5--Fold%20CV%20Verified-A93226.svg)](#benchmark-summary-5-fold-cv)

**EvoBoost** is a Scikit-Learn compatible gradient boosting framework that combines **second-order Taylor closed-form leaf optimization** with **global evolutionary search over bivariate oblique split hyperplanes** ($\mathbf{w}_k^T \mathbf{x} = \cos\phi_k \, x_{f_1} + \sin\phi_k \, x_{f_2} \ge \theta_k$). Instead of approximating diagonal or correlated decision boundaries through deep axis-aligned staircases, EvoBoost evolves compact Structure of Arrays (SoA) trees whose internal splits rotate freely while leaf weights are solved deterministically in closed form.

<p align="center">
  <img src="thesis/figures/fig3_1_workflow.png" alt="EvoBoost Five-Stage Bilevel Architecture" width="92%">
</p>

---

## Key Capabilities

1. **Bivariate Oblique & Hybrid Splits (`oblique=True`):** Each internal node evaluates a unit-norm linear projection parameterized by polar angle $\phi_k \in (-\pi, \pi]$, with an evolutionary `ObliqueToggleMutation` that can prune sparse splits back to axis-aligned cuts ($f_{k,2} = -1$) whenever orthogonal partitions suffice.
2. **Closed-Form Second-Order Taylor Leaf Optimization:** Leaf weights are excluded from genetic search and solved deterministically as $w_j^* = -G_j / (H_j + \lambda)$ with reachable-leaf complexity penalty $-\gamma |\mathcal{T}_{\text{reach}}(\mathbf{C})|$ to suppress tree bloat.
3. **Fused Numba JIT Execution & Bit-Exact Determinism:** Population initialization, tournament selection, binary subtree crossover, and six specialized mutations execute in compiled Numba JIT kernels (`0.05–0.14 s` warm-JIT training for 30 trees on medium datasets; `0.19 µs/sample` packed CPU inference). Repeated runs with the same `random_state` are bit-identical.
4. **Native Categoricals & Missing-Value Routing:** Supports pandas DataFrames and NumPy arrays natively via permutation-ordered target encoding with evolvable node-level smoothing $\alpha_k \in [0.5, 8.0]$ and evolved binary `NaN` routing bits $b_{k,\text{nan}} \in \{0, 1\}$.
5. **Flexible Training Modes:** Supports continuous regression (`SquaredErrorLoss`), binary classification (`BinaryCrossEntropyLoss`), $C$-class Softmax classification (`SoftmaxCrossEntropyLoss`), DART tree dropout (`booster="dart"`), GOSS gradient subsampling (`goss=True`), validation-based `early_stopping_rounds`, and custom differentiable objectives.
6. **Built-in Interpretability & Standalone C99 Export:** Computes post-hoc-free Oblique Structural Gain feature importances (`model.feature_importances_`) and exports numeric ensembles to zero-dependency ANSI C99 (`model.to_c_code()`).

---

## Installation

### Install directly from GitHub (`pip`)

```bash
pip install git+https://github.com/mustafacannacak-ux/evo_boost.git
```

### Install with benchmark & visualization extras

```bash
pip install "evoboost[benchmarks] @ git+https://github.com/mustafacannacak-ux/evo_boost.git"
```

### Local editable installation (for development & reproducing thesis benchmarks)

```bash
git clone https://github.com/mustafacannacak-ux/evo_boost.git
cd evo_boost
pip install -e .
```

Verify the installation:

```bash
python -c "import evoboost; from evoboost import EvoBoostClassifier, EvoBoostRegressor; print(evoboost.__version__)"
```

> **Note:** A PyPI distribution (`pip install evoboost`) is planned following journal publication. Until then, install directly from GitHub or a local clone as shown above.

---

## Quickstart & Usage

### 1. Binary Classification & Scikit-Learn Integration

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from evoboost import EvoBoostClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoBoostClassifier(
    n_estimators=30,
    learning_rate=0.10,
    population_size=60,
    generations=15,
    max_nodes=15,
    oblique=True,
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
print(f"5-Fold Mean AUC-ROC: {scores.mean():.4f} +/- {scores.std():.4f}")
```

### 2. Native Categoricals & Missing Values (`NaN`)

No manual `OneHotEncoder` or imputation is required. Pass a pandas DataFrame (or NumPy object array) directly:

```python
import numpy as np
import pandas as pd
from evoboost import EvoBoostClassifier

df = pd.DataFrame({
    "age": [25.0, 42.0, np.nan, 33.0, 48.0, 55.0],
    "city": ["Istanbul", "Ankara", "Izmir", "Istanbul", "Bursa", "Antalya"],
    "income": [7000.0, 18000.0, 4500.0, 9200.0, np.nan, 24000.0],
})
y = [0, 1, 0, 1, 1, 1]

clf = EvoBoostClassifier(n_estimators=20, learning_rate=0.10, random_state=42)
clf.fit(df, y)
probs = clf.predict_proba(df)
```

### 3. Multi-Class Softmax Classification

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from evoboost import EvoBoostClassifier

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

clf = EvoBoostClassifier(n_estimators=30, learning_rate=0.10, oblique=True, random_state=42)
clf.fit(X_tr, y_tr)
print(f"Test Accuracy: {accuracy_score(y_te, clf.predict(X_te)) * 100:.2f}%")
```

### 4. Continuous Regression & Early Stopping

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from evoboost import EvoBoostRegressor

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X[:2500], y[:2500], test_size=0.25, random_state=42)

reg = EvoBoostRegressor(
    n_estimators=50,
    learning_rate=0.15,
    max_nodes=25,
    oblique=True,
    random_state=42,
)
reg.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=5)
print(f"Best iteration: {reg.best_iteration_} | R2: {r2_score(y_val, reg.predict(X_val)):.4f}")
```

### 5. DART Dropout, GOSS & Custom Objectives

```python
from evoboost import EvoBoostClassifier, EvoBoostRegressor

# DART tree dropout + Gradient-Based One-Side Sampling (GOSS)
clf_dart = EvoBoostClassifier(
    n_estimators=30,
    booster="dart",
    rate_drop=0.2,
    skip_drop=0.5,
    goss=True,
    top_rate=0.2,
    other_rate=0.1,
    random_state=42,
)

# Custom differentiable loss callable: objective(y_true, y_pred) -> (grad, hess)
def pseudo_huber(y_true, y_pred):
    delta = 1.0
    diff = y_pred - y_true
    denom = (1.0 + (diff / delta) ** 2) ** 0.5
    grad = diff / denom
    hess = 1.0 / (denom ** 3)
    return grad, hess

reg_custom = EvoBoostRegressor(n_estimators=20, objective=pseudo_huber, random_state=42)
```

### 6. Built-in Feature Importance & ANSI C99 Export

```python
# Oblique Structural Gain feature importance (sums to 1.0)
importances = clf.feature_importances_

# Standalone zero-dependency ANSI C99 inference export (numerical models)
c_source = clf.to_c_code("evoboost_model.c", function_name="evoboost_predict")
# Compile with: gcc -O3 -shared -fPIC -o model.so evoboost_model.c -lm
```

---

## Core Hyperparameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `n_estimators` | `30` | Number of outer boosting rounds $M$. |
| `learning_rate` | `0.15` | Shrinkage factor $\eta \in (0, 1]$ applied to each weak learner. |
| `population_size` | `60` | Number of candidate chromosomes $N_p$ per boosting round. |
| `generations` | `15` | Inner evolutionary generations $G_{\max}$ per boosting round. |
| `max_nodes` | `15` | Fixed SoA slot capacity ($15 \Rightarrow D=3$, up to 8 leaves; $25 \Rightarrow D \le 4$). |
| `oblique` | `True` | Enables bivariate oblique splits ($w_1 x_{f_1} + w_2 x_{f_2} \ge \theta$). |
| `gamma` | `0.05` | Reachable-leaf complexity penalty $\gamma$ controlling structural bloat. |
| `lambda_reg` | `1.0` | $L_2$ leaf-weight regularization parameter $\lambda$. |
| `booster` | `"gbtree"` | Boosting mode: `"gbtree"` or `"dart"` (stochastic tree dropout). |
| `goss` | `False` | Enables Gradient-Based One-Side Sampling (`top_rate=0.2`, `other_rate=0.1`). |
| `subsample` / `colsample_bytree` | `1.0` / `1.0` | Row and column subsampling fractions per channel. |
| `cat_features` | `None` | Optional list of categorical column names/indices (auto-detected if `None`). |
| `random_state` | `None` | Deterministic random seed for NumPy and compiled Numba kernels. |

---

## Benchmark Summary (5-Fold CV)

All experiments below follow strict **5-fold cross-validation** (`random_state=42`) with fold-local `OrdinalEncoder` for baselines and identical ensemble budgets across all GBDT libraries ($M = 30$, $\eta = 0.10$ for classification, $\eta = 0.15$ for regression).

<p align="center">
  <img src="thesis/figures/decision_boundaries.png" alt="Empirical Decision Boundaries Comparison" width="96%">
</p>

- **Binary Classification (7 Datasets):** Mean Accuracy **87.33%** (vs. LightGBM 87.40%, XGBoost 87.19%, CatBoost 86.95%, CART 83.77%) and **1st-ranked Mean AUC-ROC (1.71)** across all five models (Friedman test: $\chi^2_{\text{Acc}} = 13.26, p = 0.0101$; $\chi^2_{\text{AUC}} = 16.57, p = 0.0023$). Notable results: *Breast Cancer* **96.14% / 0.9946 AUC**, *Banknote* **99.56% / 1.0000 AUC**, *Ionosphere* **0.9698 AUC**, *Pima Diabetes* **0.8348 AUC**.
- **Multi-Class Classification (3 Datasets):** **1st-ranked Mean Accuracy (95.96%)** across *Iris* (`96.00%`), *Wine* (`97.17%`, F1 `0.9731`), and 10-class *Optical Digits* (`94.71%`).
- **Continuous Regression (2 Datasets):** *California Housing* $R^2 = 0.7446 \pm 0.0199$ (vs. LightGBM `0.7505`, XGBoost `0.7487`); *Diabetes Progression* $R^2 = 0.4590 \pm 0.0408$ (lowest cross-fold variance among all five methods).
- **Ablation (`oblique=False` vs. `oblique=True`):** Enabling oblique hyperplanes improves accuracy on all three ablation benchmarks (*Rotated Diagonal*: `94.00% -> 95.60%`, *Breast Cancer*: `95.96% -> 96.14%`, *Titanic*: `79.99% -> 80.29%`; Wilcoxon paired delta $+0.69\%, p = 0.0581$).

<p align="center">
  <img src="thesis/figures/fig4_1_evolved_oblique_tree.png" alt="Evolved Oblique Decision Tree Example" width="96%">
</p>

---

## Reproducing Tests & Benchmarks

```bash
# Run unit test suite (determinism, NaN routing, DART, cloning, C99 export, encoder edge cases)
python -m unittest discover -s tests -v

# Run 5-fold CV benchmarks (requires evoboost[benchmarks])
python benchmarks/run_popular_benchmarks.py
python benchmarks/run_multiclass_benchmark.py
python benchmarks/run_oblique_benchmark.py
```

---

## Repository Layout

```text
evo_boost/
├── evoboost/               # Installable Python package (from evoboost import ...)
│   ├── __init__.py
│   ├── models.py           # BaseEvoBoost, EvoBoostClassifier, EvoBoostRegressor
│   └── core/               # Fused Numba JIT genetics, metrics, encoder, evolver
├── core/ & models.py       # Backward-compatible root re-export shims
├── tests/                  # Automated unittest suite
├── benchmarks/             # 5-fold CV benchmark suites & Q1 figure generators
├── docs/                   # Bilingual GitHub Pages documentation site (EN / TR)
├── thesis/                 # Manuscript LaTeX sources & 300 DPI RGB figures
└── pyproject.toml          # PEP 621 package metadata & dependencies
```

---

## Citation

```bibtex
@article{nacak2026evoboost,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {EvoBoost: Evolutionary Gradient Boosted Oblique Decision Trees with Second-Order Analytic Leaf Optimization},
  year    = {2026},
  note    = {Department of Statistics / Data Science Graduate Program, Hacettepe University}
}
```

## License

Released under the [MIT License](LICENSE).
