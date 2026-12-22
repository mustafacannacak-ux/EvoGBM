# Changelog

All notable changes to **EvoGBM** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
