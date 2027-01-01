# Changelog

Notable changes to EvoGBM are listed here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version is
below 1.0, minor releases may contain breaking changes; they are marked below.

## [Unreleased]

### Changed
- Rewrote the README (English and Turkish) with a parameter overview, clearer
  guidance on when not to use the library, and development instructions.
- Added `CONTRIBUTING.md`, issue/PR templates, Dependabot and a `ruff`
  configuration. CI now also runs `ruff check`.
- Tidied comments and module docstrings in the package.
- Training is about 1.5-2x faster on the benchmark tables (up to 4,600 rows)
  and about 5x faster at 50,000 rows. The search kernel now routes blocks of rows through a tree
  node by node instead of walking each row down the tree, and elites are no
  longer re-evaluated. Fitted trees and predictions are bit-identical to 0.2.0.
- Row sampling (`subsample`, `goss`, `prefix_subsampling`) trains about 2x faster
  on a table of 400,000 rows and 136 features. The sampled rows were stored in
  the wrong memory order for the search kernel. Fitted trees are unchanged.
- Compiled kernels are cached on disk. Only the first run after installation
  compiles; the first `fit()` of later sessions no longer waits for it.
- `predict()` is several times faster on tables with categorical columns and
  about 2-5x faster on large numeric tables.
- **Breaking:** `cat_features` entries that do not exist in `X` raise
  `ValueError`. They used to be ignored.
- **Breaking:** hyperparameters are validated in `fit()`. Values such as
  `generations=0` or `elitism_ratio=2` raise `ValueError` instead of failing
  later, or crashing the interpreter.
- `random_state` also accepts a `numpy.random.RandomState`.
- `benchmarks/run_large_scale_benchmark.py` compares EvoGBM with LightGBM,
  XGBoost and CatBoost on Covertype, HIGGS and MSLR-WEB10K (about 500,000 rows).
- `benchmarks/run_search_ablation.py` measures the effect of two-feature splits
  and of genetic search against random search on 29 datasets.
- `benchmarks/run_tuned_comparison.py` compares tuned EvoGBM, LightGBM, XGBoost
  and CatBoost with early stopping on the same datasets. The README and the
  benchmark page report both results.
- `benchmarks/run_oblique_comparison.py` adds miter, a library with random oblique
  splits, to the tuned comparison. With four libraries in the correction, the
  differences from LightGBM and XGBoost are no longer significant.
- `benchmarks/tree_search/` measures how the search budget per tree and three
  changes to the splits affect the final model.
- `benchmarks/requirements.txt` pins the library versions behind the published
  benchmark results.
- `benchmarks/make_paper_figures.py` draws the data figures of the paper from
  fitted models. The paper and SHAP figures have a new, plainer style.
- The documentation has a new home page, a shorter theory page and a benchmark
  page that includes the large tables. Its figures come from fitted models
  (`benchmarks/make_docs_figures.py`) and follow the light or dark theme.
- The training loop in `models.py` is split into smaller methods and the C
  exporter lives in its own module. In `evogbm.core`, `PopulationEvolver` has a
  new signature and the unused fitness evaluators are gone.

### Fixed
- `EvoGBMClassifier` with a custom `objective` returned raw margins from
  `predict_proba()` and used 0.5 instead of 0 as the margin cut-off in
  `predict()`. Validation loss for early stopping is now the log-loss.
- `early_stopping_rounds` restored the best round only if training stopped
  early. It now does so as well when `n_estimators` is reached first.
- `best_iteration_` from an earlier `fit()` survived a refit without `eval_set`.
- Changing `learning_rate`, `oblique` or `max_nodes` with `set_params()` after
  `fit()` changed the predictions of the fitted model or broke them.
- Integer category codes were treated as unseen categories when the same column
  arrived as floats, which pandas does as soon as a value is missing.
- NumPy integers in `cat_features` were ignored.
- Category counts were rounded to integers under `sample_weight`; weights
  summing to one gave a count of zero for every category.
- `to_c_code()` wrote constants with eight fixed decimals, which lost small
  standard deviations, thresholds and leaf values. Constants now round-trip
  exactly. `function_name` must be a valid C identifier.
- Feature indices overflowed on tables with more than 32767 columns.
- `subsample < 1` failed on tables with fewer than 10 rows.
- A `TypeError` raised inside a user-written `GeneticOperator` was swallowed and
  the operator was called a second time.
- Custom objectives returning arrays of the wrong shape are rejected.
- Benchmarks: the warm-up skipped the multi-class kernels and the baseline
  libraries, so the first fold of *Iris* included JIT compilation and the first
  fold of *Titanic* included the start-up of LightGBM. Timings were re-measured.
  The quoted inference speed was not reproducible and now states its batch size.
- The docs described `feature_importances_` as weighted by split gain. It uses
  the absolute leaf values below each split.

## [0.2.0] - 2026-12-22

### Added
- `sample_weight` in `fit()` for both estimators. Weights are used for the
  initial prediction, feature standardization, leaf values, GOSS, target
  encoding and the reported training loss.
- Input validation through scikit-learn's `validate_data` and
  `__sklearn_tags__`. Both estimators now pass `check_estimator`, and that
  check runs in the test suite.
- Python 3.14 in the CI matrix.

### Changed
- **Breaking:** `ordered_boosting` is renamed to `prefix_subsampling`. The old
  name suggested CatBoost-style ordered boosting, but the option only takes a
  random prefix of a permutation as the row sample each round.
- Fixed the mixin order of the estimators, so `is_classifier()` /
  `is_regressor()` return `True` and `scoring="roc_auc"` works in
  `cross_val_score`.
- Minimum scikit-learn version raised from 1.3 to 1.6.
- Benchmark wording in the README and docs now reflects the significance
  tests: the top four models are within the Nemenyi critical difference.

### Fixed
- String class labels passed as a plain Python list were silently
  mislabelled.
- `EvoTargetEncoder` fell back to positional indexing when DataFrame column
  names did not match (now raises `ValueError`), and raised `KeyError` on
  integer column names.
- `NaN`/`inf`/complex targets, `inf` or unsupported objects in `X`, 1-D `X`
  and sparse input now raise clear errors instead of failing later.
- A custom `objective` with three or more classes, and `early_stopping_rounds`
  without `eval_set`, now raise `ValueError`.
- `fit()` no longer calls `np.random.seed()` and so leaves the global NumPy
  RNG untouched.

### Removed
- **Breaking:** the `use_cuda` parameter. It never enabled GPU training;
  training runs on CPU through Numba.

## [0.1.2] - 2026-12-22

### Fixed
- Broken image links in the PyPI description and in the Read the Docs pages
  after figures moved to `docs/assets/`.

### Removed
- The unused CUDA prototype (`_cuda_engine.py`) and old smoke/benchmark
  scripts.

## [0.1.1] - 2026-12-22

### Changed
- Reorganised the repository: documentation under `docs/`, paper material
  under `paper/`, tests under `tests/`.
- New Read the Docs theme and fuller NumPy-style docstrings for the public
  classes.

## [0.1.0] - 2026-12-22

First public beta.

- `EvoGBMClassifier` (binary and multi-class) and `EvoGBMRegressor` with a
  scikit-learn compatible API.
- Trees with two-feature oblique splits found by a genetic algorithm; leaf
  values from the closed-form second-order solution `-G / (H + lambda)`.
- Native handling of missing values: each split evolves a direction for
  `NaN`.
- Categorical features through `EvoTargetEncoder` (ordered target statistics
  with a per-node smoothing parameter; one-vs-rest statistics for
  multi-class).
- DART, GOSS, early stopping on an `eval_set`, and custom objectives.
- `feature_importances_` based on split gain.
- `to_c_code()` to export a fitted numeric model as standalone C99.
- Deterministic results for a fixed `random_state`.

[Unreleased]: https://github.com/mustafacannacak-ux/EvoGBM/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/mustafacannacak-ux/EvoGBM/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/mustafacannacak-ux/EvoGBM/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/mustafacannacak-ux/EvoGBM/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mustafacannacak-ux/EvoGBM/releases/tag/v0.1.0
