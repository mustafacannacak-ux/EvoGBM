# 30-Dataset Benchmarks

EvoGBM was evaluated against **CART**, **XGBoost**, **LightGBM**, and
**CatBoost** across **30 tabular benchmark datasets** (504 total features:
446 numeric, 58 categorical) under identical 5-fold cross-validation splits
(`random_state=42`) with fold-local preprocessing.

## Classification Results

| Benchmark Suite | Metric | CART | XGB | LGBM | CatBoost | **EvoGBM** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Binary (15, fixed \(M=30\)) | Acc (%) | 82.53 | 86.22 | **86.45** | 86.08 | 86.26 (r. 2.37) |
| Binary (15, fixed \(M=30\)) | AUC-ROC | 0.8270 | 0.8983 | 0.9020 | 0.9009 | **0.9032** (r. 2.20) |
| Binary (15, Nested HPO) | Acc (%) | 83.01 | 86.35 | 86.68 | **86.87** | 86.70 (r. 2.33) |
| Binary (15, Nested HPO) | AUC-ROC | 0.8461 | 0.9008 | 0.9025 | **0.9085** | 0.9065 (r. 2.27) |
| Multi-Class (7, fixed) | Acc (%) | 74.96 | 83.10 | 83.96 | 81.43 | **84.17** (r. 1.79) |
| Multi-Class (7, fixed) | Macro-F1 | 0.6902 | 0.7837 | **0.8109** | 0.7443 | 0.7997 (r. 1.43) |

## Regression Results

| Benchmark Suite | Metric | CART | XGB | LGBM | CatBoost | **EvoGBM** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Regression (7, fixed \(M=30\)) | Mean \(R^2\) | 0.6279 | 0.7557 | 0.7601 | 0.7395 | **0.7637** (r. 1.86) |
| Regression (7, fixed \(M=30\)) | Mean RMSE | 12.3335 | 10.3902 | 10.1805 | 10.2052 | **10.1520** (r. 1.86) |

## Empirical Decision Boundaries

<figure class="fig-card">
  <img src="../assets/decision_boundaries.png" alt="Empirical Decision Boundaries Comparison">
  <figcaption>Figure 1. Decision boundaries across synthetic and rotated geometric benchmarks comparing axis-aligned trees with EvoGBM bivariate oblique splits</figcaption>
</figure>

## Key Takeaways

- **Statistical Comparability vs. GBDTs:** Omnibus Friedman significance is driven primarily by all four GBDT ensembles outperforming CART. Pairwise mean-rank differences among EvoGBM, LightGBM, XGBoost, and CatBoost stay below the Nemenyi critical difference (`CD = 1.58` for binary, `CD = 2.31` for multi-class and regression; Holm-adjusted \(p \ge 0.14\) on binary, \(p \ge 0.0625\) on multi-class/regression).
- **Compact Oblique Trees:** Depth-3 EvoGBM trees (at most 8 leaves) deliver statistically comparable accuracy to depth-4 axis-aligned GBDTs (up to 16 leaves). On *California Housing*, EvoGBM averages 11.25 &plusmn; 1.85 active leaves.
- **Oblique Ablation:** On three datasets, bivariate oblique splits add 0.98 percentage points on average over axis-aligned evolutionary trees (Wilcoxon \(W = 84.50\), one-sided \(p = 0.0222\) over 15 pooled, non-independent folds). Most of it comes from the synthetic task; the gain is +0.18 on *Breast Cancer* and +0.31 on *Titanic*, reaching +2.47% on *Rotated Diagonal* (95.53% vs. 93.07%) and +4.33% over XGBoost on \(x_1 + 1.4x_2 \ge 0\) (93.33% vs. 89.00%).
- **Multi-Class Categorical Encoding:** Class-specific one-vs-rest ordered target encoding lifts *Car Evaluation* from 81.14% / 0.4005 to 90.45% / 0.6961 Macro-F1 (ahead of CART 86.23% / 0.5762, CatBoost 89.18% / 0.5682, and XGBoost's Macro-F1 of 0.6781). Leaf-wise LightGBM (94.16% / 0.8301) still leads on deterministic discrete rule tables without continuous geometry.

## When to Use EvoGBM (and When Not To)

**Use EvoGBM when:**

- Your table is small-to-medium (\(n \lesssim 10^4\)) with correlated numeric features or tilted/diagonal boundaries.
- Shallow, compact trees (`max_nodes=15`, depth 3) or standalone ANSI C99 export (`to_c_code()`) are valuable.
- Fast CPU inference on small batches matters (0.37&nbsp;&micro;s/sample vs. 0.74&nbsp;&micro;s/sample for XGBoost at 300 rows; at 100,000 rows XGBoost is faster).

**Prefer LightGBM, XGBoost, or CatBoost when:**

- Training wall-clock time dominates on large datasets (\(n \gtrsim 50\text{k}\)) or many classes (\(C \ge 10\)).
- The problem is a purely discrete/categorical rule table without continuous geometry (*Car Evaluation*).
- You require sparse matrix (`scipy.sparse`) support or GPU-accelerated training.

### Median CPU Training Time (Per Fold, Warm-JIT)

| Protocol | LightGBM | XGBoost | CatBoost | **EvoGBM** | Relative vs. LightGBM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Binary (15 datasets, \(M=30\)) | 0.007&nbsp;s | 0.013&nbsp;s | 0.044&nbsp;s | **0.060&nbsp;s** | ~8&times; slower |
| Regression (7 datasets, \(M=30\)) | 0.006&nbsp;s | 0.009&nbsp;s | 0.041&nbsp;s | **0.062&nbsp;s** | ~11&times; slower |
| Multi-class (7 datasets, \(M=30\)) | 0.010&nbsp;s | 0.023&nbsp;s | 0.042&nbsp;s | **0.186&nbsp;s** | ~18&times; slower |
| Nested 5-Fold HPO (12 cand., 15 binary) | 0.36&nbsp;s | 0.74&nbsp;s | 2.13&nbsp;s | **2.57&nbsp;s** | ~7&times; slower |

## Reproducing Benchmarks

```bash
pip install "evogbm[benchmarks]"
python benchmarks/run_30dataset_benchmarks.py
python benchmarks/run_nested_hpo_benchmark.py
python benchmarks/generate_supplementary_package.py
```

Full per-dataset CSV tables and all 30 SHAP diagnostic reports live in
[`paper/supplementary/`](https://github.com/mustafacannacak-ux/EvoGBM/tree/main/paper/supplementary).
