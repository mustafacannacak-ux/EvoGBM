---
title: EvoGBM, gradient boosting with two-feature splits
description: A scikit-learn compatible gradient boosting library whose trees can split on a weighted sum of two features.
hide:
  - navigation
  - toc
---

<div class="evo-hero" markdown="0">
  <div>
    <h1>Gradient boosting that can split along a diagonal</h1>
    <p class="evo-lead">
      EvoGBM is a Python library for tabular data. A tree node may test a weighted
      sum of two features instead of a single one. A small genetic algorithm searches
      for the splits, leaf values are computed in closed form, and the estimators
      follow the scikit-learn API.
    </p>
    <div class="evo-actions">
      <a class="evo-btn-primary" href="user-guide/quickstart/">Get started</a>
      <a class="evo-btn-secondary" href="benchmarks/">See the benchmarks</a>
    </div>
    <div class="evo-install">
      <span class="evo-install-prompt">$</span>
      <span>pip install evogbm</span>
    </div>
  </div>

  <div class="evo-diagram-panel">
--8<-- "docs/assets/hero.html"
    <div class="evo-diagram-footer">
      <span class="evo-legend-dot"><span class="evo-swatch-line"></span>one EvoGBM split, 5 errors</span>
      <span class="evo-legend-dot"><span class="evo-swatch-stair"></span>CART with 6 leaves, 3 errors</span>
    </div>
  </div>
</div>

<div class="evo-strip" markdown="0">
  <div class="evo-metric">
    <div class="evo-metric-value">2.20</div>
    <div class="evo-metric-label">Mean rank, binary AUC</div>
    <div class="evo-metric-note">15 datasets, tied with LightGBM</div>
  </div>
  <div class="evo-metric">
    <div class="evo-metric-value">1.79</div>
    <div class="evo-metric-label">Mean rank, multi-class accuracy</div>
    <div class="evo-metric-note">7 datasets, LightGBM 2.36</div>
  </div>
  <div class="evo-metric">
    <div class="evo-metric-value">1.86</div>
    <div class="evo-metric-label">Mean rank, regression R&sup2;</div>
    <div class="evo-metric-note">7 datasets, LightGBM 2.43</div>
  </div>
  <div class="evo-metric">
    <div class="evo-metric-value">10&times; slower</div>
    <div class="evo-metric-label">Training time against LightGBM</div>
    <div class="evo-metric-note">median of 29 datasets, CPU</div>
  </div>
</div>

Ranks compare four boosting libraries with 30 trees each and a single CART tree, and
1 is the best. In this setting the differences between EvoGBM, LightGBM, XGBoost and CatBoost are not
statistically significant. After tuning with early stopping, EvoGBM had a lower
test loss than LightGBM on 19 and XGBoost on 22 of 29 datasets, with a median gain of
about 2%, and did not differ significantly from CatBoost. [miter](https://github.com/misterekkk/miter),
a library with random oblique splits, had a lower loss than EvoGBM on 21 datasets. With all four
libraries in the correction, none of these differences is significant. Tuning took more than
20 times longer than for LightGBM. [Benchmarks](benchmarks.md) has the full tables and the limits of
these results.

<div class="evo-split-section" markdown="1">

<div markdown="1">

## Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = EvoGBMClassifier(learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
print(f"AUC: {roc_auc_score(y_test, proba):.4f}")
```

</div>

<div markdown="1">

## How it works

<div class="evo-spec-list" markdown="0">
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Two-feature splits</span>
<a class="evo-spec-link" href="theory/">Theory &rarr;</a>
</div>
<p class="evo-spec-desc">A node stores two features, an angle and a threshold. It can also drop the second feature and become an ordinary split.</p>
</div>
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Closed-form leaf values</span>
<a class="evo-spec-link" href="theory/#stage-3-search">Theory &rarr;</a>
</div>
<p class="evo-spec-desc">Gradients and Hessians give the best value of every leaf directly, so the genetic search only handles the splits.</p>
</div>
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Categories and missing values</span>
<a class="evo-spec-link" href="user-guide/categoricals-and-nan/">Guide &rarr;</a>
</div>
<p class="evo-spec-desc">Categories are encoded with ordered target statistics. Each node learns which side missing values go to.</p>
</div>
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Importances and C export</span>
<a class="evo-spec-link" href="user-guide/advanced/">Guide &rarr;</a>
</div>
<p class="evo-spec-desc">Feature importances come from the fitted trees. Numeric models can be exported to a C file without dependencies.</p>
</div>
</div>

</div>

</div>

<div class="evo-split-section" markdown="1">

<div markdown="1">

## Use it when

- the table has up to about 10,000 rows,
- numeric features are correlated, or the class boundary is tilted,
- you want shallow trees that can be read or exported.

</div>

<div markdown="1">

## Use something else when

- the table has 50,000 rows or more, or 10 or more classes. At 500,000 rows
  LightGBM and XGBoost were both faster and more accurate;
- the data is mostly categorical rules without numeric structure;
- you need sparse input or GPU training.

</div>

</div>
