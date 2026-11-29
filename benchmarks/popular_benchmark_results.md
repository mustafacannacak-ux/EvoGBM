# EvoBoost 5-Fold CV Multi-Dataset Benchmark Results

| Dataset | Task | Model | Accuracy (%) | AUC-ROC | Time (s) | R2 | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Titanic Survival | classification | Baseline CART | 79.22 ± 1.69% | 0.8251 ± 0.0190 | 0.002 | nan | nan |
| Titanic Survival | classification | XGBoost | 80.98 ± 1.78% | 0.8606 ± 0.0315 | 0.026 | nan | nan |
| Titanic Survival | classification | LightGBM | 80.37 ± 2.43% | 0.8567 ± 0.0316 | 0.269 | nan | nan |
| Titanic Survival | classification | CatBoost | 79.15 ± 2.05% | 0.8397 ± 0.0264 | 0.073 | nan | nan |
| Titanic Survival | classification | EvoBoost (Ours) | 80.29 ± 1.86% | 0.8583 ± 0.0193 | 0.110 | nan | nan |
| Breast Cancer Diagnostic | classification | Baseline CART | 92.80 ± 2.30% | 0.9068 ± 0.0330 | 0.004 | nan | nan |
| Breast Cancer Diagnostic | classification | XGBoost | 95.26 ± 1.31% | 0.9888 ± 0.0067 | 0.012 | nan | nan |
| Breast Cancer Diagnostic | classification | LightGBM | 95.61 ± 1.57% | 0.9908 ± 0.0071 | 0.006 | nan | nan |
| Breast Cancer Diagnostic | classification | CatBoost | 95.78 ± 1.16% | 0.9919 ± 0.0058 | 0.049 | nan | nan |
| Breast Cancer Diagnostic | classification | EvoBoost (Ours) | 96.14 ± 1.72% | 0.9946 ± 0.0041 | 0.057 | nan | nan |
| Banknote Authentication | classification | Baseline CART | 97.08 ± 0.76% | 0.9882 ± 0.0049 | 0.002 | nan | nan |
| Banknote Authentication | classification | XGBoost | 98.54 ± 0.51% | 0.9995 ± 0.0003 | 0.006 | nan | nan |
| Banknote Authentication | classification | LightGBM | 99.05 ± 0.59% | 0.9996 ± 0.0004 | 0.006 | nan | nan |
| Banknote Authentication | classification | CatBoost | 97.45 ± 0.51% | 0.9981 ± 0.0009 | 0.033 | nan | nan |
| Banknote Authentication | classification | EvoBoost (Ours) | 99.56 ± 0.58% | 1.0000 ± 0.0000 | 0.073 | nan | nan |
| Ionosphere Radar | classification | Baseline CART | 89.74 ± 4.65% | 0.8926 ± 0.0498 | 0.002 | nan | nan |
| Ionosphere Radar | classification | XGBoost | 92.87 ± 3.26% | 0.9598 ± 0.0258 | 0.010 | nan | nan |
| Ionosphere Radar | classification | LightGBM | 94.02 ± 2.26% | 0.9629 ± 0.0183 | 0.006 | nan | nan |
| Ionosphere Radar | classification | CatBoost | 93.45 ± 2.65% | 0.9688 ± 0.0200 | 0.046 | nan | nan |
| Ionosphere Radar | classification | EvoBoost (Ours) | 93.16 ± 2.47% | 0.9698 ± 0.0150 | 0.051 | nan | nan |
| Synthetic Non-Linear XOR | classification | Baseline CART | 82.92 ± 15.09% | 0.8378 ± 0.1380 | 0.001 | nan | nan |
| Synthetic Non-Linear XOR | classification | XGBoost | 90.92 ± 1.57% | 0.9178 ± 0.0124 | 0.007 | nan | nan |
| Synthetic Non-Linear XOR | classification | LightGBM | 90.75 ± 1.72% | 0.9252 ± 0.0088 | 0.006 | nan | nan |
| Synthetic Non-Linear XOR | classification | CatBoost | 91.33 ± 1.38% | 0.9257 ± 0.0092 | 0.032 | nan | nan |
| Synthetic Non-Linear XOR | classification | EvoBoost (Ours) | 91.33 ± 1.38% | 0.9233 ± 0.0094 | 0.075 | nan | nan |
| German Credit (Risk) | classification | Baseline CART | 71.50 ± 4.05% | 0.7045 ± 0.0325 | 0.002 | nan | nan |
| German Credit (Risk) | classification | XGBoost | 75.50 ± 0.71% | 0.7766 ± 0.0238 | 0.007 | nan | nan |
| German Credit (Risk) | classification | LightGBM | 74.90 ± 1.16% | 0.7730 ± 0.0315 | 0.006 | nan | nan |
| German Credit (Risk) | classification | CatBoost | 74.70 ± 0.60% | 0.7685 ± 0.0282 | 0.040 | nan | nan |
| German Credit (Risk) | classification | EvoBoost (Ours) | 73.90 ± 2.33% | 0.7688 ± 0.0344 | 0.091 | nan | nan |
| Pima Indians Diabetes | classification | Baseline CART | 73.16 ± 6.43% | 0.7574 ± 0.0727 | 0.002 | nan | nan |
| Pima Indians Diabetes | classification | XGBoost | 76.29 ± 2.83% | 0.8232 ± 0.0241 | 0.006 | nan | nan |
| Pima Indians Diabetes | classification | LightGBM | 77.08 ± 1.37% | 0.8248 ± 0.0232 | 0.006 | nan | nan |
| Pima Indians Diabetes | classification | CatBoost | 76.82 ± 2.56% | 0.8270 ± 0.0283 | 0.032 | nan | nan |
| Pima Indians Diabetes | classification | EvoBoost (Ours) | 76.95 ± 2.02% | 0.8348 ± 0.0224 | 0.062 | nan | nan |
| California Housing | regression | Baseline CART | nan | nan | 0.004 | 0.5621 ± 0.0196 | 0.7793 ± 0.0282 |
| California Housing | regression | XGBoost | nan | nan | 0.008 | 0.7487 ± 0.0115 | 0.5903 ± 0.0211 |
| California Housing | regression | LightGBM | nan | nan | 0.006 | 0.7505 ± 0.0149 | 0.5881 ± 0.0224 |
| California Housing | regression | CatBoost | nan | nan | 0.037 | 0.7064 ± 0.0185 | 0.6382 ± 0.0308 |
| California Housing | regression | EvoBoost (Ours) | nan | nan | 0.135 | 0.7446 ± 0.0199 | 0.5948 ± 0.0275 |
| Diabetes Progression (Reg) | regression | Baseline CART | nan | nan | 0.001 | 0.2535 ± 0.1129 | 65.7660 ± 4.0670 |
| Diabetes Progression (Reg) | regression | XGBoost | nan | nan | 0.006 | 0.4136 ± 0.0899 | 58.2672 ± 3.3891 |
| Diabetes Progression (Reg) | regression | LightGBM | nan | nan | 0.005 | 0.4493 ± 0.0969 | 56.3936 ± 3.6008 |
| Diabetes Progression (Reg) | regression | CatBoost | nan | nan | 0.031 | 0.4743 ± 0.0786 | 55.1758 ± 3.0015 |
| Diabetes Progression (Reg) | regression | EvoBoost (Ours) | nan | nan | 0.059 | 0.4590 ± 0.0408 | 56.1655 ± 2.5647 |

## Binary 7-Dataset Aggregate Summary

| Model | Mean Accuracy (%) | Mean Rank (Acc) | Mean Rank (AUC) |
| --- | --- | --- | --- |
| Baseline CART | 83.77% | 4.86 | 5.00 |
| XGBoost | 87.19% | 2.86 | 3.00 |
| LightGBM | 87.40% | 2.14 | 2.57 |
| CatBoost | 86.95% | 2.86 | 2.71 |
| EvoBoost (Ours) | 87.33% | 2.29 | 1.71 |

Friedman chi2 (Acc) = 13.2571 (p = 0.0101); chi2 (AUC) = 16.5714 (p = 0.0023)
