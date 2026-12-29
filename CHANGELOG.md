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
- Tidied comments and module docstrings in the package. No behaviour changes.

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
