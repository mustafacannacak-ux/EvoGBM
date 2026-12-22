<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm_logo.png" alt="EvoGBM Logo" width="440">
</p>

# EvoGBM: Evolutionary Oblique Gradient Boosting Machine

**English** | [Türkçe](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/README.tr.md) | [Documentation (Read the Docs)](https://evogbm.readthedocs.io/en/stable/)

[![PyPI](https://img.shields.io/pypi/v/evogbm.svg?color=1B4F72)](https://pypi.org/project/evogbm/)
[![Docs](https://readthedocs.org/projects/evogbm/badge/?version=stable)](https://evogbm.readthedocs.io/en/stable/)
[![CI](https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml/badge.svg)](https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-1B4F72.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-117A65.svg)](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/API-Scikit--Learn%20Compatible-2C3E50.svg)](https://scikit-learn.org/)
[![Numba JIT](https://img.shields.io/badge/Engine-Numba%20Parallel%20JIT-1B4F72.svg)](https://numba.pydata.org/)
[![Benchmarks](https://img.shields.io/badge/Validation-5--Fold%20CV%20Verified-A93226.svg)](#benchmark-summary-30-datasets-5-fold-cv)

**EvoGBM** is a Scikit-Learn compatible gradient boosting framework that combines **second-order Taylor closed-form leaf optimization** with **global evolutionary search over bivariate oblique split hyperplanes** ($\mathbf{w}_k^T \mathbf{x} = \cos\phi_k \, x_{f_1} + \sin\phi_k \, x_{f_2} \ge \theta_k$). Instead of approximating diagonal or correlated decision boundaries through deep axis-aligned staircases, EvoGBM evolves compact Structure of Arrays (SoA) trees whose internal splits rotate freely while leaf weights are solved deterministically in closed form.

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/fig3_1_workflow.png" alt="EvoGBM Five-Stage Bilevel Architecture" width="92%">
</p>

---

## Key Capabilities

1. **Bivariate Oblique & Hybrid Splits (`oblique=True`):** Each internal node evaluates a unit-norm linear projection parameterized by polar angle $\phi_k \in (-\pi, \pi]$, with an evolutionary `ObliqueToggleMutation` that can prune sparse splits back to axis-aligned cuts ($f_{k,2} = -1$) whenever orthogonal partitions suffice.
2. **Closed-Form Second-Order Taylor Leaf Optimization:** Leaf weights are excluded from genetic search and solved deterministically as $w_j^* = -G_j / (H_j + \lambda)$ with reachable-leaf complexity penalty $-\gamma |\mathcal{T}_{\text{reach}}(\mathbf{C})|$ to suppress tree bloat.
3. **Fused Numba JIT Execution & Bit-Exact Determinism:** Population initialization, tournament selection, binary subtree crossover, and six specialized mutations execute in compiled Numba JIT kernels (`0.05–0.28 s` warm-JIT training for 30 trees on binary/regression benchmarks; `0.22 µs/sample` packed CPU inference). Repeated runs with the same `random_state` are bit-identical.
4. **Native Categoricals & Missing-Value Routing:** Supports pandas DataFrames and NumPy arrays natively via permutation-ordered target encoding with evolvable node-level smoothing $\alpha_k \in [0.5, 8.0]$ and evolved binary `NaN` routing bits $b_{k,\text{nan}} \in \{0, 1\}$.
5. **Flexible Training Modes:** Supports continuous regression (`SquaredErrorLoss`), binary classification (`BinaryCrossEntropyLoss`), $C$-class Softmax classification (`SoftmaxCrossEntropyLoss`), DART tree dropout (`booster="dart"`), GOSS gradient subsampling (`goss=True`), validation-based `early_stopping_rounds`, and custom differentiable objectives.
6. **Built-in Interpretability & Standalone C99 Export:** Computes post-hoc-free Oblique Structural Gain feature importances (`model.feature_importances_`) and exports numeric ensembles to zero-dependency ANSI C99 (`model.to_c_code()`).

---

## Installation

### Install from PyPI (`pip`)

```bash
pip install evogbm
```

### Install with benchmark & visualization extras

```bash
pip install "evogbm[benchmarks]"
```

### Install the latest development version from GitHub

```bash
pip install git+https://github.com/mustafacannacak-ux/EvoGBM.git
```

### Local editable installation (for development & reproducing thesis benchmarks)

```bash
git clone https://github.com/mustafacannacak-ux/EvoGBM.git
cd EvoGBM
pip install -e ".[dev]"
```

Verify the installation:

```bash
python -c "import evogbm; from evogbm import EvoGBMClassifier, EvoGBMRegressor; print(evogbm.__version__)"
```

---

## Quickstart & Usage

### 1. Binary Classification & Scikit-Learn Integration

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoGBMClassifier(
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
from evogbm import EvoGBMClassifier

df = pd.DataFrame({
    "age": [25.0, 42.0, np.nan, 33.0, 48.0, 55.0],
    "city": ["Istanbul", "Ankara", "Izmir", "Istanbul", "Bursa", "Antalya"],
    "income": [7000.0, 18000.0, 4500.0, 9200.0, np.nan, 24000.0],
})
y = [0, 1, 0, 1, 1, 1]

clf = EvoGBMClassifier(n_estimators=20, learning_rate=0.10, random_state=42)
clf.fit(df, y)
probs = clf.predict_proba(df)
```

### 3. Multi-Class Softmax Classification

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from evogbm import EvoGBMClassifier

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

clf = EvoGBMClassifier(n_estimators=30, learning_rate=0.10, oblique=True, random_state=42)
clf.fit(X_tr, y_tr)
print(f"Test Accuracy: {accuracy_score(y_te, clf.predict(X_te)) * 100:.2f}%")
```

### 4. Continuous Regression & Early Stopping

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from evogbm import EvoGBMRegressor

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X[:2500], y[:2500], test_size=0.25, random_state=42)

reg = EvoGBMRegressor(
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
from evogbm import EvoGBMClassifier, EvoGBMRegressor

# DART tree dropout + Gradient-Based One-Side Sampling (GOSS)
clf_dart = EvoGBMClassifier(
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

reg_custom = EvoGBMRegressor(n_estimators=20, objective=pseudo_huber, random_state=42)
```

### 6. Built-in Feature Importance & ANSI C99 Export

```python
# Oblique Structural Gain feature importance (sums to 1.0)
importances = clf.feature_importances_

# Standalone zero-dependency ANSI C99 inference export (numerical models)
c_source = clf.to_c_code("evogbm_model.c", function_name="evogbm_predict")
# Compile with: gcc -O3 -shared -fPIC -o model.so evogbm_model.c -lm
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
| `prefix_subsampling` | `False` | Enables random permutation-prefix row subsampling per round. |
| `subsample` / `colsample_bytree` | `1.0` / `1.0` | Row and column subsampling fractions per channel. |
| `sample_weight` | `None` | Optional non-negative sample weights passed to `fit(X, y, sample_weight=...)`. |
| `cat_features` | `None` | Optional list of categorical column names/indices (auto-detected if `None`). |
| `random_state` | `None` | Deterministic random seed for NumPy and compiled Numba kernels. |

---

## Benchmark Summary (30 Datasets, 5-Fold CV)

All experiments below follow strict **5-fold cross-validation** (`random_state=42`) with fold-local `OrdinalEncoder` for baselines and identical ensemble budgets across all GBDT libraries ($M = 30$, $\eta = 0.10$ for classification, $\eta = 0.15$ for regression).

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/decision_boundaries.png" alt="Empirical Decision Boundaries Comparison" width="88%">
</p>

- **Binary Classification (15 Diverse Datasets):** **Competitive mean AUC-ROC (`0.9032`, mean rank `2.20`, tied with LightGBM)** and **`86.26%` Mean Accuracy** (mean rank `2.37`; vs. LightGBM `86.45%`, XGBoost `86.22%`, CatBoost `86.08%`, CART `82.53%`). Omnibus Friedman tests are significant primarily because all four GBDT methods outperform CART ($\chi^2_{\text{Acc}} = 28.51, p = 9.82\times 10^{-6}$; $\chi^2_{\text{AUC}} = 33.01, p = 1.19\times 10^{-6}$; Nemenyi CD = `1.58`); pairwise rank differences among EvoGBM, XGBoost, LightGBM, and CatBoost remain below CD (Holm-adjusted $p \ge 0.14$).
- **Multi-Class Classification (7 Datasets):** **Lowest mean ranks on Accuracy (`84.17%`, mean rank `1.79`) and Macro-F1 (`0.7997`, mean rank `1.43`; vs. LightGBM `83.96%` / `0.8109`, XGBoost `83.10%` / `0.7837`, CatBoost `81.43%` / `0.7443`)**, leading per-dataset on correlated geometric shapes (*Vehicle Silhouettes* `76.60%`) and forensic oxide profiles (*Glass* `78.08%`), while remaining statistically comparable to other GBDTs (Nemenyi CD = `2.31`; Holm-adjusted $p \ge 0.0625$). On purely categorical *Car Evaluation*, class-specific one-vs-rest ordered target encoding reaches `90.45%` / `0.6961` Macro-F1, trailing LightGBM (`94.16%` / `0.8301`).
- **Continuous Regression (7 Datasets):** **Lowest mean ranks on $R^2$ (`0.7637`, mean rank `1.86`) and RMSE (`10.1520`, mean rank `1.86`)**, ahead of CART (`0.6279`, Nemenyi-significant) and statistically comparable to LightGBM (`0.7601`), XGBoost (`0.7557`), and CatBoost (`0.7395`) within Nemenyi CD = `2.31` (Holm-adjusted $p \ge 0.23$).
- **Ablation (`oblique=False` vs. `oblique=True`):** Paired bivariate oblique splits lift accuracy across *Rotated Diagonal* (`93.07% -> 95.53%`), *Breast Cancer* (`95.96% -> 96.14%`), and *Titanic* (`79.99% -> 80.29%`) with a statistically significant paired gain (`+0.98%`, Wilcoxon $W = 84.50$, one-sided $p = 0.0222$).

## When to Use EvoGBM (and When Not To)

EvoGBM trades slower CPU training for shallower, rotated bivariate splits (`oblique=True`) that avoid deep axis-aligned staircases on correlated numeric data.

**Good fit:**
- Small-to-medium tabular datasets ($n \lesssim 10^4$) with correlated continuous features or diagonal/rotated decision boundaries.
- Problems where compact, shallow trees (`max_nodes=15`, depth 3) or zero-dependency ANSI C99 deployment (`to_c_code()`) matter.
- Mixed numeric/categorical data with missing values (`NaN`) where low-latency CPU inference is desirable (`0.22 µs/sample` vs. `0.68 µs/sample` for XGBoost).

**Prefer LightGBM / XGBoost / CatBoost instead when:**
- Training wall-clock speed dominates on large datasets ($n \gtrsim 50\text{k}$) or high class counts ($C \ge 10$).
- The data is purely discrete/categorical rule tables without continuous geometry (e.g., *Car Evaluation*, where LightGBM leads by `+3.71%` accuracy / `+0.134` Macro-F1).
- You need sparse matrix input (`scipy.sparse`) or GPU-accelerated training (EvoGBM runs on parallel CPU Numba JIT kernels).

### Median CPU Training Time (Per Fold, Warm-JIT, AMD Ryzen 7 9700X)

| Protocol | LightGBM | XGBoost | CatBoost | **EvoGBM** | Relative vs. LightGBM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Binary (15 datasets, $M=30$) | `0.008 s` | `0.011 s` | `0.045 s` | **`0.100 s`** | ~13× slower |
| Regression (7 datasets, $M=30$) | `0.006 s` | `0.009 s` | `0.038 s` | **`0.101 s`** | ~17× slower |
| Multi-class (7 datasets, $M=30$) | `0.011 s` | `0.023 s` | `0.042 s` | **`0.426 s`** | ~40× slower |
| Nested 5-Fold HPO (12 cand., 15 binary) | `0.34 s` | `0.76 s` | `1.97 s` | **`4.39 s`** | ~13× slower |

## Supplementary Material & Dataset Statistics

Full feature-level descriptive statistics across all **30 benchmark datasets (504 total attributes: 446 numerical, 58 categorical)**—including mean, standard deviation, median, $Q_1, Q_3$, IQR, min, max, Fisher-Pearson skewness, excess kurtosis, categorical cardinality, mode share, Shannon entropy, and missingness—plus all 30 per-dataset Monte Carlo SHAP vs. Oblique Structural Gain ($\mathcal{I}_f$) plots are available in [`paper/supplementary/README.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/paper/supplementary/README.md) (machine-readable CSVs: [`dataset_summary.csv`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/paper/supplementary/dataset_summary.csv), [`feature_statistics.csv`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/paper/supplementary/feature_statistics.csv), [`shap_summary_30.csv`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/paper/supplementary/shap_summary_30.csv)).

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/fig4_1_evolved_oblique_tree.png" alt="Evolved Oblique Decision Tree Example" width="88%">
</p>

---

## Reproducing Tests & Benchmarks

```bash
# Run unit test suite (determinism, NaN routing, DART, cloning, C99 export, encoder edge cases)
python -m unittest discover -s tests -v

# Run 30-dataset fixed-budget & Nested 5-Fold HPO benchmarks (requires evogbm[benchmarks])
python benchmarks/run_30dataset_benchmarks.py
python benchmarks/run_nested_hpo_benchmark.py
python benchmarks/generate_supplementary_package.py
```

---

## Repository Layout

```text
EvoGBM/
├── evogbm/                 # Installable Python package (from evogbm import ...)
│   ├── __init__.py         # Single-source version & public exports
│   ├── models.py           # BaseEvoGBM, EvoGBMClassifier, EvoGBMRegressor
│   └── core/               # Fused Numba JIT genetics, metrics, encoder, evolver
├── docs/                   # Read the Docs documentation (MkDocs Material + API)
├── tests/                  # Automated unittest suite (including sklearn check_estimator)
├── benchmarks/             # 5-fold CV benchmark suites & figure generators
├── paper/
│   └── supplementary/      # 30-dataset stats CSVs, reports & SHAP plots
├── .github/workflows/      # CI tests, packaging, docs & PyPI Trusted Publishing
├── MANIFEST.in             # Strict sdist allowlist for lean PyPI releases
├── CITATION.cff            # GitHub citation metadata
├── CHANGELOG.md            # Release history
├── mkdocs.yml              # MkDocs Material configuration
├── .readthedocs.yaml       # Read the Docs build configuration
└── pyproject.toml          # PEP 621 metadata & single-source dynamic version
```

---

## Citation

```bibtex
@article{nacak2026evogbm,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {EvoGBM: Evolutionary Oblique Gradient Boosting Machine with Second-Order Analytic Leaf Optimization},
  year    = {2026},
  note    = {Department of Statistics / Data Science Graduate Program, Hacettepe University}
}
```

## License

Released under the [MIT License](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE).
