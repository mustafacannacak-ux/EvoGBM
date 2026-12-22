# Benchmarks

EvoGBM was evaluated against **CART**, **XGBoost**, **LightGBM**, and **CatBoost** across **30 tabular benchmark datasets** (`504` total features: `446` numeric, `58` categorical) under strict 5-fold cross-validation (`random_state=42`) with fold-local preprocessing.

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/thesis/figures/decision_boundaries.png" alt="Empirical Decision Boundaries Comparison" width="90%">
</p>

## Summary Results

| Task Suite | Metric | CART | XGBoost | LightGBM | CatBoost | **EvoGBM (Proposed)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Binary (15 datasets, fixed \(M=30, \eta=0.10\))** | Mean Acc (%) | 82.53 | 86.22 | **86.45** | 86.08 | 86.26 (rank 2.37) |
| **Binary (15 datasets, fixed \(M=30, \eta=0.10\))** | Mean AUC-ROC | 0.8270 | 0.8983 | 0.9020 | 0.9009 | **0.9032** (tied #1, rank 2.20) |
| **Binary (15 datasets, Nested 5-Fold HPO, 12 cfgs)** | Mean Acc (%) | 83.01 | 86.35 | 86.68 | **86.87** | 86.70 (rank 2.33) |
| **Binary (15 datasets, Nested 5-Fold HPO, 12 cfgs)** | Mean AUC-ROC | 0.8461 | 0.9008 | 0.9025 | **0.9085** | 0.9065 (rank 2.27) |
| **Multi-Class (7 datasets, \(M=30, \eta=0.10\))** | Mean Acc (%) | 77.77 | 82.22 | 83.82 | 81.91 | **84.17** (#1, rank 1.79) |
| **Multi-Class (7 datasets, \(M=30, \eta=0.10\))** | Mean Macro-F1 (Rank) | 0.6746 (4.71) | 0.7618 (3.29) | **0.8055** (2.21) | 0.7524 (3.36) | 0.7997 (**#1 rank 1.43**) |
| **Regression (7 datasets, \(M=30, \eta=0.15\))** | Mean \(R^2\) | 0.6279 | 0.7557 | 0.7601 | 0.7395 | **0.7637** (#1, rank 1.86) |
| **Regression (7 datasets, \(M=30, \eta=0.15\))** | Mean RMSE | 12.3335 | 10.3902 | 10.1805 | 10.2052 | **10.1520** (#1, rank 1.86) |

## Key Highlights

- **Shallow Oblique Efficiency:** Depth-3 EvoGBM trees (`<= 8` leaves) match or outperform depth-4 axis-aligned GBDTs (`<= 16` leaves). On *California Housing*, EvoGBM averages `11.25 ± 1.85` active leaves.
- **Ablation (`oblique=False` vs `oblique=True`):** Paired bivariate oblique evolution achieves a statistically significant `+0.98%` gain over axis-aligned evolutionary trees (Wilcoxon \(W = 84.50\), one-sided \(p = 0.0222\)), reaching `+2.47%` on *Rotated Diagonal* (`95.53%` vs `93.07%`) and `+4.33%` over XGBoost on \(x_1 + 1.4x_2 \ge 0\) (`93.33%` vs `89.00%`).
- **Multi-Class Categorical Upgrade:** Switching `EvoTargetEncoder` to class-specific one-vs-rest channels lifts *Car Evaluation* from `81.14% / 0.4005` to `90.45% / 0.6961` Macro-F1 (ahead of CART `86.23% / 0.5762`, CatBoost `89.18% / 0.5682`, and XGBoost's Macro-F1 `0.6781`), while leaf-wise LightGBM (`94.16% / 0.8301`) still leads on deterministic discrete rule tables.
- **CPU Runtime Profile (Fixed-Budget `M=30`):** Warm-JIT EvoGBM training medians are `0.100 s` (binary), `0.101 s` (regression), and `0.426 s` (multi-class); packed CPU inference takes `0.22 µs/sample` (vs `0.68 µs/sample` for XGBoost).

## Reproducing Benchmarks

```bash
pip install "evogbm[benchmarks]"
python benchmarks/run_30dataset_benchmarks.py
python benchmarks/run_nested_hpo_benchmark.py
python benchmarks/generate_supplementary_package.py
```

Full per-dataset CSV tables and all 30 SHAP diagnostic reports are available in [`supplementary/`](https://github.com/mustafacannacak-ux/EvoGBM/tree/main/supplementary).
