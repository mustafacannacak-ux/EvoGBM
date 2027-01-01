# Advanced Features

## DART Dropout, GOSS, Prefix Subsampling & Sample Weights

EvoGBM supports **DART** stochastic tree dropout (`booster="dart"`) to curb over-specialization in late boosting rounds, **GOSS** (Gradient-Based One-Side Sampling, `goss=True`) to focus evolution on high-gradient instances, **permutation-prefix subsampling** (`prefix_subsampling=True`), and non-negative **`sample_weight`** in `fit()`.

```python
from evogbm import EvoGBMClassifier

clf = EvoGBMClassifier(
    n_estimators=30,
    learning_rate=0.10,
    booster="dart",
    rate_drop=0.2,
    skip_drop=0.5,
    goss=True,
    top_rate=0.2,
    other_rate=0.1,
    random_state=42,
)
# clf.fit(X, y, sample_weight=weights)
```

In multi-class Softmax boosting, DART scales dropped tree weights once per boosting round (not \(C\) times), and `early_stopping_rounds` restores the exact `best_iteration_` and DART weight snapshot, also when `n_estimators` is reached before the patience runs out.

## Custom Differentiable Objectives

Supply any callable `objective(y_true, y_pred) -> (grad, hess)` returning first- and second-order derivatives with respect to the raw prediction (supported for regression and binary classification, where `y_pred` is the log-odds margin and `predict_proba` applies the sigmoid; raises `ValueError` for multi-class classification with 3+ classes):

```python
import numpy as np
from evogbm import EvoGBMRegressor

def pseudo_huber(y_true, y_pred):
    delta = 1.0
    diff = y_pred - y_true
    denom = np.sqrt(1.0 + (diff / delta) ** 2)
    grad = diff / denom
    hess = 1.0 / (denom ** 3)
    return grad, hess

reg = EvoGBMRegressor(n_estimators=20, learning_rate=0.15, objective=pseudo_huber, random_state=42)
```

## Oblique Structural Gain Feature Importance

`feature_importances_` returns the **Oblique Structural Gain** (\(\mathcal{I}_f\)). Every reachable split receives the sum of the absolute leaf values below it and shares that amount between its two features in proportion to their squared weights \((w_{k,1}^2, w_{k,2}^2)\). The values are read from the fitted trees, need no extra predictions and sum to `1.0`.

```python
importances = clf.feature_importances_
```

Across the 30-dataset benchmark, \(\mathcal{I}_f\) has a Spearman rank correlation of at least 0.8 with permutation SHAP on 27 of 30 datasets. The agreement is weak on tables with strongly collinear features, for example 0.36 on *Energy Efficiency*.

## Standalone ANSI C99 Export (`to_c_code()`)

Numerical EvoGBM ensembles can be exported to zero-dependency standalone ANSI C99 source code for embedded or latency-critical deployment without Python:

```python
c_source = clf.to_c_code("evogbm_model.c", function_name="evogbm_predict")
```

Compile as a shared library:

```bash
gcc -O3 -shared -fPIC -o model.so evogbm_model.c -lm
```

!!! warning "Categorical models"
    `to_c_code()` currently targets numerical feature pipelines and raises `NotImplementedError` for models fitted with categorical features.
