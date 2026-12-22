# Changelog

All notable changes to **EvoGBM** are tracked here and in [`CHANGELOG.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CHANGELOG.md).

EvoGBM follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`MAJOR.MINOR.PATCH`):

- **PATCH** (`0.1.0 -> 0.1.1`): Bug fixes and documentation updates without API changes.
- **MINOR** (`0.1.0 -> 0.2.0`): Backward-compatible features and performance improvements.
- **MAJOR** (`0.x -> 1.0.0`): Stable production release or breaking API changes.

## [0.1.2] - 2026-12-22

- Fixed PyPI `README.md` figure URLs to reference `docs/assets/` and switched Read the Docs figures to local relative `../assets/` paths.
- Removed unused `evogbm/core/_cuda_engine.py`, legacy smoke scripts, and superseded prototype benchmark scripts.

## [0.1.1] - 2026-12-22

- Streamlined repository layout (`paper/manuscript/`, `paper/supplementary/`, `examples/`, single `docs/`, removed legacy root shims, deduplicated 30 SHAP PNGs).
- Redesigned Read the Docs site with a full-width hero landing page, KPI cards, Material grid cards, non-overflowing benchmark tables, dark-mode contrast fixes, and framed publication figures.
- Enriched NumPy-style API docstrings across `EvoGBMClassifier`, `EvoGBMRegressor`, `BaseEvoGBM`, `EvoTargetEncoder`, and loss classes with full parameter tables and `ruff`-formatted signatures.
- Updated PyPI `README.md` raw figure and supplementary links to `paper/`.

## [0.1.0] - 2026-12-22 (Initial Beta Release)

- Scikit-Learn compatible `EvoGBMClassifier` and `EvoGBMRegressor` estimators.
- Bilevel evolutionary-analytic training combining unit-circle bivariate oblique splits (\(\mathbb{S}^1\)) with closed-form second-order Taylor leaf weights.
- Contiguous Structure-of-Arrays (SoA) chromosomes, fused Numba parallel JIT kernels, and bit-exact determinism via `random_state`.
- `EvoTargetEncoder` with fold-local ordered target statistics, per-node evolved smoothing \(\alpha_k \in [0.5, 8.0]\), and \(C\)-channel one-vs-rest encoding for multi-class Softmax boosting.
- Native IEEE-754 `NaN` routing bits evolved per internal node.
- DART dropout (`booster="dart"`), GOSS subsampling (`goss=True`), `early_stopping_rounds`, and `CustomObjectiveLoss`.
- Zero-overhead Oblique Structural Gain (`feature_importances_`) and standalone ANSI C99 export (`to_c_code()`).
- Automated CI, PyPI Trusted Publishing (OIDC), and Read the Docs documentation.
