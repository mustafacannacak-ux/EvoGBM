# EvoGBM 5-Fold CV Ablation Study Results

This is a second sample of the ablation in `results_30datasets.md`. The features of Rotated Diagonal are uniform on [-3, 3]^2 here and normal there, and the baselines encode the categorical columns of Titanic differently.

| Dataset | Model | Accuracy (%) | AUC-ROC | Time (s) |
| --- | --- | --- | --- | --- |
| Rotated Diagonal (x1 + 1.5*x2 > 0) | Baseline CART | 93.27 ± 0.65% | 0.9394 ± 0.0076 | 0.002 |
| Rotated Diagonal (x1 + 1.5*x2 > 0) | XGBoost (Axis-Aligned) | 93.87 ± 1.15% | 0.9582 ± 0.0096 | 0.022 |
| Rotated Diagonal (x1 + 1.5*x2 > 0) | LightGBM (Axis-Aligned) | 93.80 ± 1.09% | 0.9567 ± 0.0093 | 0.260 |
| Rotated Diagonal (x1 + 1.5*x2 > 0) | EvoGBM (Ablated, oblique=False) | 94.00 ± 0.76% | 0.9573 ± 0.0112 | 0.074 |
| Rotated Diagonal (x1 + 1.5*x2 > 0) | EvoGBM (Full, oblique=True) | 95.60 ± 1.02% | 0.9543 ± 0.0128 | 0.083 |
| Breast Cancer (WDBC, d=30) | Baseline CART | 92.80 ± 2.30% | 0.9068 ± 0.0330 | 0.004 |
| Breast Cancer (WDBC, d=30) | XGBoost (Axis-Aligned) | 95.26 ± 1.31% | 0.9888 ± 0.0067 | 0.011 |
| Breast Cancer (WDBC, d=30) | LightGBM (Axis-Aligned) | 95.61 ± 1.57% | 0.9908 ± 0.0071 | 0.006 |
| Breast Cancer (WDBC, d=30) | EvoGBM (Ablated, oblique=False) | 95.96 ± 2.12% | 0.9923 ± 0.0053 | 0.050 |
| Breast Cancer (WDBC, d=30) | EvoGBM (Full, oblique=True) | 96.14 ± 1.72% | 0.9946 ± 0.0041 | 0.052 |
| Titanic Survival (d=7, Mixed) | Baseline CART | 79.22 ± 1.69% | 0.8251 ± 0.0190 | 0.001 |
| Titanic Survival (d=7, Mixed) | XGBoost (Axis-Aligned) | 80.98 ± 1.78% | 0.8606 ± 0.0315 | 0.009 |
| Titanic Survival (d=7, Mixed) | LightGBM (Axis-Aligned) | 80.37 ± 2.43% | 0.8567 ± 0.0316 | 0.007 |
| Titanic Survival (d=7, Mixed) | EvoGBM (Ablated, oblique=False) | 79.99 ± 2.32% | 0.8524 ± 0.0273 | 0.101 |
| Titanic Survival (d=7, Mixed) | EvoGBM (Full, oblique=True) | 80.29 ± 1.86% | 0.8583 ± 0.0193 | 0.091 |

Wilcoxon signed-rank test (15 fold pairs, Oblique > Axis-Aligned): mean delta = +0.69%, W = 77.50, p = 0.0581
