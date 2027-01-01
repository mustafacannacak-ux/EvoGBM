<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm-logo-dark.png">
    <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm-logo-light.png" alt="EvoGBM" width="300">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/evogbm/"><img src="https://img.shields.io/pypi/v/evogbm.svg?color=1B4F72" alt="PyPI"></a>
  <a href="https://pypi.org/project/evogbm/"><img src="https://img.shields.io/pypi/pyversions/evogbm.svg" alt="Python versions"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml"><img src="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://evogbm.readthedocs.io/en/stable/"><img src="https://readthedocs.org/projects/evogbm/badge/?version=stable" alt="Docs"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-117A65.svg" alt="License: MIT"></a>
</p>

<p align="center">
  English | <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/README.tr.md">Türkçe</a> | <a href="https://evogbm.readthedocs.io/en/stable/">Documentation</a>
</p>

EvoGBM is a gradient boosting library for tabular data. Its trees can split on a weighted sum of two features (`w1*x1 + w2*x2 >= t`) instead of a single feature, which lets a shallow tree follow a tilted boundary without stacking up axis-aligned steps. Splits are searched with a small genetic algorithm; leaf values are computed in closed form from gradients and Hessians, as in XGBoost.

The estimators follow the scikit-learn API, so they work with `Pipeline`, `cross_val_score`, `GridSearchCV` and `clone`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/boundary-comparison-dark.svg">
    <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/boundary-comparison-light.svg" alt="Decision boundaries: a staircase for XGBoost and a tilted line for EvoGBM" width="720">
  </picture>
  <br>
  <em>A tilted class boundary, learned by XGBoost at depth 4 and by EvoGBM at depth 3.</em>
</p>

> **Status:** beta. The API may still change between minor versions before 1.0; breaking changes are listed in the [changelog](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CHANGELOG.md).

## Installation

```bash
pip install evogbm
```

Python 3.10 or newer and `scikit-learn>=1.6` are required. The first `fit()` after installation compiles the Numba kernels, which takes several seconds; the result is cached on disk and reused by later sessions.

## Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoGBMClassifier(n_estimators=30, learning_rate=0.1, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
print(f"AUC: {scores.mean():.4f} +/- {scores.std():.4f}")
# AUC: 0.9946 +/- 0.0041
```

`EvoGBMRegressor` works the same way. A few other things that are supported out of the box:

- missing values (`NaN`); each split learns which side they go to
- categorical columns via `cat_features=[...]`, using ordered target statistics
- `sample_weight`, early stopping with `eval_set`, DART (`booster="dart"`) and GOSS (`goss=True`)
- custom objectives given as a `(grad, hess)` callable
- exporting a fitted numeric model to a dependency-free C file with `to_c_code()`

## The parameters that matter most

| Parameter | Default | What it does |
| :--- | :---: | :--- |
| `n_estimators` | 30 | Number of boosting rounds. |
| `learning_rate` | 0.15 | Shrinkage applied to each tree. |
| `max_nodes` | 15 | Node slots per tree (15 = depth 3, up to 8 leaves). |
| `oblique` | `True` | Allow two-feature splits. Set `False` for ordinary axis-aligned trees. |
| `population_size` | 60 | Candidate trees per round in the genetic search. |
| `generations` | 15 | Search iterations per round. Fit time grows roughly with `population_size * generations`. |
| `lambda_reg`, `gamma` | 1.0, 0.05 | L2 penalty on leaf values and per-leaf complexity penalty. |
| `random_state` | `None` | Fix it for reproducible results. |

The full list is in the [API reference](https://evogbm.readthedocs.io/en/stable/api/estimators/).

## When EvoGBM is a good fit

It is meant for small and medium tables (up to roughly 10k rows) where numeric features are correlated or the class boundary is diagonal, and for cases where you want shallow, compact trees. Prediction is fast on small batches: about 0.35 µs per row at 300 rows on our test machine, against 0.71 µs for XGBoost. At 100k rows XGBoost is faster. The C export makes it easy to embed a model.

It is the wrong tool when:

- you have large tables (50k+ rows) or many classes (10+), since the genetic search is much slower than histogram-based boosting. In our tests at 500k rows LightGBM and XGBoost were also more accurate;
- the data is mostly discrete rule-like categories with no continuous structure;
- you need sparse (`scipy.sparse`) input or GPU training. EvoGBM is CPU-only.

For those cases LightGBM, XGBoost or CatBoost are better choices.

## Benchmarks

### Same settings, 30 trees

29 datasets, 5-fold CV, 30 trees for every model, CPU only (AMD Ryzen 7 9700X). Numbers are mean ranks, lower is better.

| Model | Binary AUC (15) | Multi-class acc. (7) | Regression R² (7) | Median fit time / fold |
| :--- | :---: | :---: | :---: | :---: |
| **EvoGBM** | 2.20 | 1.79 | 1.86 | 0.058 s |
| LightGBM | 2.20 | 2.36 | 2.43 | 0.006 s |
| XGBoost | 3.07 | 2.64 | 2.43 | 0.009 s |
| CatBoost | 2.53 | 3.21 | 3.29 | 0.040 s |
| CART | 5.00 | 5.00 | 5.00 | 0.002 s |

The differences between EvoGBM, LightGBM, XGBoost and CatBoost are not statistically significant, so read this as comparable accuracy and not as a win. Training is slower: at the median about 1.5x CatBoost, 7x XGBoost and 10x LightGBM.

### Tuned, with early stopping

The same 29 datasets, with 20 settings per model and fold and up to 1,000 trees. The comparison is on test loss (log-loss or RMSE), and the protocol was fixed before the run. [miter](https://github.com/misterekkk/miter), which also splits on random combinations of two or three features, was added later under the same protocol.

| Library | EvoGBM has lower loss | Median change | Mean change | Holm p |
| :--- | :---: | :---: | :---: | :---: |
| LightGBM | 19 of 29 | -1.9% | +1.5% | 0.055 |
| XGBoost | 22 of 29 | -1.8% | -2.1% | 0.055 |
| CatBoost | 13 of 29 | +0.3% | +2.8% | 0.86 |
| miter | 8 of 29 | +0.9% | +10.4% | 0.12 |

EvoGBM had a lower loss than LightGBM and XGBoost on most datasets, while miter had a lower loss than EvoGBM on 21 of 29. With the correction over all four libraries, none of these differences is significant. In the original comparison without miter, the p-value was 0.04 for both LightGBM and XGBoost. Keep the limits in mind:

- the typical gain is small, and AUC, accuracy and R² show no significant difference from LightGBM, XGBoost and CatBoost;
- on Car Evaluation, where every feature is categorical, its loss was 5 to 16 times that of the other libraries, which pulls up the mean changes;
- tuning took a median of 72 s per fold on one thread, against 3 s for LightGBM and 8 s for miter;
- all results come from one set of folds, on datasets that were also used in the table above.

Details are in the [tuned comparison report](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/tuned_comparison.md) and the [miter report](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/oblique_comparison.md).

### What the design choices contribute

Two-feature splits lowered the test loss on 26 of 29 datasets with 30 trees and on 24 with early stopping (median change -2.6% and -1.3%). The genetic search beat random search with the same number of evaluations at 30 trees (26 of 29). With early stopping we found no difference (14 of 29), so at the default settings it mainly helps when the number of trees is small. Reports: [30 trees](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/search_ablation_results.md), [early stopping](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/search_ablation_early_stopping.md).

### How well must each tree be searched?

On 47 other tables we varied the number of evaluated trees per fitted tree from 56 to 12,984; the default is 816. With 16 times the default budget, the genetic search found much better single trees, and the median model needed 87 trees instead of 137. The test loss after at most 30 trees fell by 8.5%. With early stopping it fell by only 2.5%, which is not significant after correction (p = 0.10), and training took about 12 times longer. A larger budget is therefore mainly worth trying when the number of trees must stay small. Report: [search effort](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/tree_search/results.md).

### Large tables

On three tables with about 500,000 rows, LightGBM and XGBoost were more accurate than EvoGBM and trained 8 to 40 times faster.

The [benchmark page](https://evogbm.readthedocs.io/en/stable/benchmarks/) has the full tables, results with tuning, and the commands to reproduce them. The scripts and raw results are in [`benchmarks/`](https://github.com/mustafacannacak-ux/EvoGBM/tree/main/benchmarks).

## Development

```bash
git clone https://github.com/mustafacannacak-ux/EvoGBM.git
cd EvoGBM
pip install -e ".[dev]"
python -m pytest
```

See [CONTRIBUTING.md](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CONTRIBUTING.md) for details. Bug reports and questions are welcome in the [issue tracker](https://github.com/mustafacannacak-ux/EvoGBM/issues).

## Citation

If you use EvoGBM in academic work, please cite the software (GitHub's "Cite this repository" button reads [CITATION.cff](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CITATION.cff)):

```bibtex
@software{nacak_evogbm,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {{EvoGBM}: Evolutionary Oblique Gradient Boosting Machine},
  url     = {https://github.com/mustafacannacak-ux/EvoGBM},
  version = {0.2.0},
  year    = {2026}
}
```

EvoGBM was developed as part of a graduate project at the Department of Statistics, Hacettepe University.

## License

[MIT](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE)
