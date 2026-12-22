<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm_logo.png" alt="EvoGBM" width="380">
</p>

<p align="center">
  <a href="https://pypi.org/project/evogbm/"><img src="https://img.shields.io/pypi/v/evogbm.svg?color=1B4F72" alt="PyPI"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml"><img src="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://evogbm.readthedocs.io/en/stable/"><img src="https://readthedocs.org/projects/evogbm/badge/?version=stable" alt="Docs"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-117A65.svg" alt="License: MIT"></a>
</p>

<p align="center">
  English | <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/README.tr.md">Türkçe</a> | <a href="https://evogbm.readthedocs.io/en/stable/">Documentation</a>
</p>

EvoGBM is a gradient boosting library whose trees can split on a combination of two features, not just one. Splits are found with a genetic algorithm, and it follows the scikit-learn `fit`/`predict` API.

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/readme_boundary_comparison.png" alt="XGBoost axis-aligned staircase versus EvoGBM oblique diagonal boundary" width="88%">
  <br>
  <em>Axis-aligned staircase (XGBoost, depth 4) vs. smoother diagonal boundary (EvoGBM, depth 3) on a rotated linear task.</em>
</p>

## Installation

```bash
pip install evogbm
```

Requires Python 3.10+ and `scikit-learn>=1.6`. The first `fit()` call in a session compiles Numba kernels (about 1–3 s); subsequent calls reuse the cache.

## Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoGBMClassifier(
    n_estimators=30,
    learning_rate=0.10,
    oblique=True,
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
print(f"5-Fold AUC-ROC: {scores.mean():.4f} +/- {scores.std():.4f}")
```

Output:

```text
5-Fold AUC-ROC: 0.9946 +/- 0.0041
```

## When to use EvoGBM (and when not to)

Use EvoGBM when:

- Your dataset is small to medium (roughly up to 10k rows) with correlated numeric features or tilted boundaries.
- Shallow trees (depth 3, up to 8 leaves) or standalone ANSI C99 export (`to_c_code()`) are useful.
- Fast CPU inference matters (0.22 us/sample vs. 0.68 us/sample for XGBoost on the same machine).

Use LightGBM, XGBoost, or CatBoost instead when:

- Training speed matters on large tables (50k+ rows) or many classes (10+).
- The problem is purely discrete/categorical rule tables without continuous geometry.
- You need sparse matrix (`scipy.sparse`) input or GPU training (EvoGBM trains on CPU).

## Benchmarks

Summary across 29 fixed-budget datasets (5-fold CV, 30 trees, CPU-only, AMD Ryzen 7 9700X). Lower rank is better:

| Model | Binary AUC rank (15) | Multi-class Acc rank (7) | Regression R² rank (7) | Median fit time / fold |
| :--- | :---: | :---: | :---: | :---: |
| EvoGBM | 2.20 | 1.79 | 1.86 | 0.119 s |
| LightGBM | 2.20 | 2.36 | 2.43 | 0.007 s |
| XGBoost | 3.07 | 2.64 | 2.43 | 0.011 s |
| CatBoost | 2.53 | 3.21 | 3.29 | 0.042 s |
| CART | 5.00 | 5.00 | 5.00 | 0.002 s |

All four boosted models outperform CART, while pairwise rank differences among EvoGBM, LightGBM, XGBoost, and CatBoost stay within the Nemenyi critical difference.

## Documentation

Full guides, hyperparameter reference, and examples live at [evogbm.readthedocs.io](https://evogbm.readthedocs.io/en/stable/):

- [Quickstart & GridSearchCV](https://evogbm.readthedocs.io/en/stable/user-guide/quickstart/)
- [Categoricals & missing values (`NaN`)](https://evogbm.readthedocs.io/en/stable/user-guide/categoricals-and-nan/)
- [DART, GOSS, `sample_weight`, custom objectives & C99 export](https://evogbm.readthedocs.io/en/stable/user-guide/advanced/)
- [Theory & algorithm](https://evogbm.readthedocs.io/en/stable/theory/)
- [30-dataset benchmarks & nested HPO](https://evogbm.readthedocs.io/en/stable/benchmarks/) ([supplementary CSVs & SHAP plots](https://github.com/mustafacannacak-ux/EvoGBM/tree/main/paper/supplementary))
- [API reference](https://evogbm.readthedocs.io/en/stable/api/estimators/)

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

MIT License. See [LICENSE](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE).
