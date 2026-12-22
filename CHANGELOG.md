# Changelog

All notable changes to **EvoGBM** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-22

### Added
- Native `sample_weight` support in `EvoGBMClassifier.fit()` and `EvoGBMRegressor.fit()`, propagating weights through initial margins/log-odds, numeric Z-score standardization, Taylor gradient/Hessian leaf solvers (with zero-weight leaf isolation), GOSS subsampling, ordered categorical target encoding, and training loss history.
- Strict scikit-learn input validation using `validate_data` and `__sklearn_tags__` (`allow_nan=True`, `sparse=False`), managing `n_features_in_` and DataFrame `feature_names_in_`, plus full `check_estimator` regression tests for both estimators.
- Python `3.14` added to the GitHub Actions CI test matrix.

### Changed
- **Breaking:** Renamed `ordered_boosting` to `prefix_subsampling` to accurately describe its behavior (random permutation-prefix row subsampling per round).
- Fixed mixin MRO inheritance order (`ClassifierMixin, BaseEvoGBM` and `RegressorMixin, BaseEvoGBM`) so `is_classifier()` and `is_regressor()` return `True` and `cross_val_score(..., scoring="roc_auc")` works out of the box.
- Raised minimum `scikit-learn` requirement from `>=1.3` to `>=1.6`.
- Updated `README.md`, `README.tr.md`, `docs/index.md`, and `docs/benchmarks.md` to soften ranking claims to statistically defensible wording (highlighting Nemenyi CD / Holm comparability vs. XGBoost, LightGBM, and CatBoost) and added a "When to use / When not to use EvoGBM" guide with median CPU training-time comparisons.

### Fixed
- Fixed silent misclassification when string-labeled `y` was passed as a Python `list` (converted via `column_or_1d` at fit entry).
- Fixed `EvoTargetEncoder` silently falling back to positional indexing on mismatched DataFrame column names (now raises `ValueError`) and fixed `KeyError` on integer-named DataFrames.
- Blocked `NaN`/`inf`/complex values in `y`, `inf`/complex/unsupported objects in `X`, 1D `X`, and sparse matrices with clear errors.
- Rejected custom `objective` with `n_classes >= 3` in `EvoGBMClassifier` (`ValueError`) and `early_stopping_rounds` without `eval_set` (`ValueError`).
- Removed global `np.random.seed()` mutation inside `_fit_ensemble()` and isolated Python fallback RNG calls inside `PopulationEvolver` and mutation operators.

### Removed
- **Breaking:** Removed the unused `use_cuda` parameter from `BaseEvoGBM` (and `cuda_engine` from `PopulationEvolver`); training executes on parallel CPU Numba JIT kernels.

## [0.1.2] - 2026-12-22

### Fixed
- Updated PyPI `README.md` figure URLs to point to `docs/assets/` (`fig3_1_workflow.png`, `decision_boundaries.png`, `fig4_1_evolved_oblique_tree.png`) so all images render cleanly after moving manuscript drafts out of the public branch.
- Switched Read the Docs figure embeds in `docs/theory.md` and `docs/benchmarks.md` to local relative `../assets/` paths.

### Removed
- Removed unused `evogbm/core/_cuda_engine.py`, legacy smoke scripts, and superseded prototype benchmark scripts for a leaner wheel and repository.

## [0.1.1] - 2026-12-22

### Changed
- Streamlined repository layout: removed legacy root shims (`core/`, `models.py`), moved smoke scripts into `tests/`, moved the experiment notebook into `examples/`, unified documentation under `docs/`, and consolidated manuscript and supplementary artifacts under `paper/` with deduplicated SHAP figures.
- Redesigned Read the Docs documentation site with a full-width hero landing page, KPI cards, Material feature grid, compact non-overflowing benchmark tables, dark-mode link contrast fixes, and framed publication figures.
- Enriched NumPy-style API docstrings across `EvoGBMClassifier`, `EvoGBMRegressor`, `BaseEvoGBM`, `EvoTargetEncoder`, and loss classes with complete parameter tables and `ruff`-formatted signatures.
- Updated `README.md` raw figure and supplementary links to match the `paper/` directory layout for PyPI rendering.

## [0.1.0] - 2026-12-22 (Initial Beta Release)

### Added
- Scikit-Learn compatible estimators `EvoGBMClassifier` and `EvoGBMRegressor` inheriting from `BaseEvoGBM`.
- Bilevel evolutionary-analytic training engine combining non-greedy genetic search over unit-circle bivariate oblique splits ($\mathbb{S}^1$) with closed-form second-order Taylor leaf weights ($w_j^* = -G_j / (H_j + \lambda)$).
- Contiguous Structure-of-Arrays (SoA) chromosome representation with sentinel-based early branch termination, fused Numba parallel JIT kernels, and bit-exact determinism via `random_state`.
- `EvoTargetEncoder` with fold-local ordered target statistics, per-node evolved smoothing $\alpha_k \in [0.5, 8.0]$, and class-specific $C$-channel one-vs-rest statistics for multi-class Softmax boosting.
- Native IEEE-754 missing-value (`NaN`) routing bits evolved per internal node.
- DART stochastic tree dropout (`booster="dart"`), GOSS gradient-based subsampling (`goss=True`), validation-based `early_stopping_rounds`, and pluggable custom differentiable objectives (`CustomObjectiveLoss`).
- Zero-overhead native Oblique Structural Gain feature importance (`feature_importances_`).
- Standalone zero-dependency ANSI C99 inference exporter (`to_c_code()`) for numerical ensembles.
- Single-source dynamic versioning (`evogbm.__version__`), PEP 561 `py.typed` marker, lean `MANIFEST.in` packaging, GitHub Actions CI/PyPI Trusted Publishing workflows, and Read the Docs (MkDocs Material + `mkdocstrings`) documentation site.
