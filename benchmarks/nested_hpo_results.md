# Equal-Budget Nested 5-Fold CV HPO Benchmark Across 15 Binary Datasets (12 Candidates / Model)

| Dataset | Model | Accuracy (%) | AUC-ROC | HPO+Refit Time (s/fold) |
| --- | --- | --- | --- | --- |
| Titanic Survival | CART | 79.53 ± 2.72 | 0.8441 ± 0.0309 | 0.17 |
| Titanic Survival | XGBoost | 80.06 ± 2.31 | 0.8574 ± 0.0339 | 0.54 |
| Titanic Survival | LightGBM | 80.29 ± 2.62 | 0.8544 ± 0.0309 | 0.56 |
| Titanic Survival | CatBoost | 79.98 ± 2.57 | 0.8573 ± 0.0244 | 1.57 |
| Titanic Survival | GenBoost | 80.37 ± 1.69 | 0.8557 ± 0.0233 | 4.44 |
| German Credit Risk | CART | 71.20 ± 3.80 | 0.7024 ± 0.0476 | 0.37 |
| German Credit Risk | XGBoost | 75.20 ± 2.52 | 0.7804 ± 0.0243 | 0.81 |
| German Credit Risk | LightGBM | 76.40 ± 2.44 | 0.7684 ± 0.0295 | 0.57 |
| German Credit Risk | CatBoost | 75.40 ± 1.24 | 0.7845 ± 0.0217 | 2.14 |
| German Credit Risk | GenBoost | 74.40 ± 2.22 | 0.7754 ± 0.0311 | 4.47 |
| Breast Cancer (WDBC) | CART | 92.09 ± 2.47 | 0.9329 ± 0.0235 | 0.21 |
| Breast Cancer (WDBC) | XGBoost | 96.13 ± 1.81 | 0.9919 ± 0.0061 | 0.77 |
| Breast Cancer (WDBC) | LightGBM | 95.78 ± 1.29 | 0.9925 ± 0.0062 | 0.32 |
| Breast Cancer (WDBC) | CatBoost | 96.49 ± 1.47 | 0.9935 ± 0.0050 | 2.51 |
| Breast Cancer (WDBC) | GenBoost | 96.49 ± 1.24 | 0.9935 ± 0.0085 | 3.38 |
| Banknote Auth. | CART | 96.87 ± 0.75 | 0.9916 ± 0.0056 | 0.11 |
| Banknote Auth. | XGBoost | 99.49 ± 0.55 | 1.0000 ± 0.0000 | 0.47 |
| Banknote Auth. | LightGBM | 99.42 ± 0.50 | 0.9999 ± 0.0001 | 0.27 |
| Banknote Auth. | CatBoost | 99.56 ± 0.71 | 1.0000 ± 0.0001 | 1.60 |
| Banknote Auth. | GenBoost | 99.71 ± 0.27 | 0.9999 ± 0.0001 | 4.58 |
| Ionosphere Radar | CART | 88.03 ± 2.67 | 0.9064 ± 0.0266 | 0.20 |
| Ionosphere Radar | XGBoost | 92.59 ± 2.46 | 0.9592 ± 0.0302 | 0.66 |
| Ionosphere Radar | LightGBM | 94.01 ± 1.68 | 0.9637 ± 0.0154 | 0.31 |
| Ionosphere Radar | CatBoost | 93.16 ± 2.78 | 0.9707 ± 0.0166 | 2.22 |
| Ionosphere Radar | GenBoost | 92.88 ± 2.71 | 0.9713 ± 0.0193 | 2.95 |
| Pima Diabetes | CART | 73.56 ± 3.22 | 0.7907 ± 0.0381 | 0.11 |
| Pima Diabetes | XGBoost | 77.59 ± 3.58 | 0.8267 ± 0.0334 | 0.45 |
| Pima Diabetes | LightGBM | 76.43 ± 1.88 | 0.8215 ± 0.0305 | 0.22 |
| Pima Diabetes | CatBoost | 76.30 ± 1.41 | 0.8339 ± 0.0248 | 1.45 |
| Pima Diabetes | GenBoost | 77.34 ± 2.51 | 0.8356 ± 0.0248 | 3.20 |
| Synthetic XOR | CART | 89.50 ± 1.16 | 0.9157 ± 0.0156 | 0.09 |
| Synthetic XOR | XGBoost | 90.50 ± 2.11 | 0.9245 ± 0.0098 | 0.43 |
| Synthetic XOR | LightGBM | 91.33 ± 1.30 | 0.9225 ± 0.0132 | 0.21 |
| Synthetic XOR | CatBoost | 91.42 ± 1.46 | 0.9213 ± 0.0105 | 1.46 |
| Synthetic XOR | GenBoost | 91.50 ± 1.59 | 0.9236 ± 0.0095 | 4.04 |
| Credit Approval | CART | 83.33 ± 4.00 | 0.9127 ± 0.0207 | 0.36 |
| Credit Approval | XGBoost | 85.65 ± 3.59 | 0.9351 ± 0.0202 | 1.08 |
| Credit Approval | LightGBM | 86.23 ± 2.55 | 0.9377 ± 0.0216 | 0.53 |
| Credit Approval | CatBoost | 87.25 ± 3.63 | 0.9411 ± 0.0237 | 1.80 |
| Credit Approval | GenBoost | 85.80 ± 2.99 | 0.9366 ± 0.0182 | 4.95 |
| Adult Census | CART | 83.23 ± 1.09 | 0.8723 ± 0.0136 | 0.41 |
| Adult Census | XGBoost | 84.73 ± 1.10 | 0.9090 ± 0.0107 | 0.90 |
| Adult Census | LightGBM | 84.83 ± 0.67 | 0.9099 ± 0.0117 | 0.67 |
| Adult Census | CatBoost | 85.07 ± 0.71 | 0.9116 ± 0.0093 | 2.05 |
| Adult Census | GenBoost | 84.43 ± 0.90 | 0.9079 ± 0.0091 | 8.70 |
| Heart Statlog | CART | 74.07 ± 10.67 | 0.7890 ± 0.0738 | 0.11 |
| Heart Statlog | XGBoost | 79.63 ± 5.62 | 0.8661 ± 0.0371 | 0.37 |
| Heart Statlog | LightGBM | 80.74 ± 5.44 | 0.8656 ± 0.0260 | 0.19 |
| Heart Statlog | CatBoost | 84.07 ± 3.01 | 0.8931 ± 0.0282 | 1.25 |
| Heart Statlog | GenBoost | 81.11 ± 5.16 | 0.8744 ± 0.0412 | 2.44 |
| Sonar | CART | 72.11 ± 4.90 | 0.7643 ± 0.0590 | 0.26 |
| Sonar | XGBoost | 85.10 ± 7.73 | 0.9177 ± 0.0397 | 0.76 |
| Sonar | LightGBM | 85.59 ± 5.41 | 0.9465 ± 0.0472 | 0.34 |
| Sonar | CatBoost | 84.67 ± 7.25 | 0.9463 ± 0.0600 | 2.45 |
| Sonar | GenBoost | 86.09 ± 6.60 | 0.9439 ± 0.0380 | 2.59 |
| Spambase | CART | 91.52 ± 0.88 | 0.9365 ± 0.0048 | 0.62 |
| Spambase | XGBoost | 95.15 ± 0.62 | 0.9868 ± 0.0026 | 1.28 |
| Spambase | LightGBM | 95.11 ± 0.76 | 0.9876 ± 0.0026 | 0.78 |
| Spambase | CatBoost | 94.89 ± 0.37 | 0.9862 ± 0.0034 | 3.42 |
| Spambase | GenBoost | 94.63 ± 0.40 | 0.9850 ± 0.0026 | 8.00 |
| QSAR Biodeg. | CART | 81.99 ± 1.08 | 0.8540 ± 0.0167 | 0.29 |
| QSAR Biodeg. | XGBoost | 86.73 ± 0.67 | 0.9295 ± 0.0144 | 0.90 |
| QSAR Biodeg. | LightGBM | 87.30 ± 1.25 | 0.9314 ± 0.0117 | 0.57 |
| QSAR Biodeg. | CatBoost | 87.68 ± 1.16 | 0.9335 ± 0.0129 | 2.58 |
| QSAR Biodeg. | GenBoost | 87.58 ± 1.51 | 0.9377 ± 0.0113 | 4.39 |
| Blood Transfusion | CART | 79.68 ± 1.22 | 0.7190 ± 0.0145 | 0.09 |
| Blood Transfusion | XGBoost | 77.14 ± 1.90 | 0.7311 ± 0.0215 | 0.52 |
| Blood Transfusion | LightGBM | 77.01 ± 0.63 | 0.7363 ± 0.0232 | 0.28 |
| Blood Transfusion | CatBoost | 77.54 ± 2.77 | 0.7550 ± 0.0214 | 1.29 |
| Blood Transfusion | GenBoost | 78.61 ± 1.20 | 0.7570 ± 0.0248 | 3.12 |
| Bank Marketing | CART | 88.43 ± 1.11 | 0.7598 ± 0.0125 | 0.40 |
| Bank Marketing | XGBoost | 89.53 ± 1.36 | 0.8973 ± 0.0192 | 0.83 |
| Bank Marketing | LightGBM | 89.70 ± 1.86 | 0.8999 ± 0.0221 | 0.60 |
| Bank Marketing | CatBoost | 89.60 ± 1.33 | 0.8994 ± 0.0206 | 1.97 |
| Bank Marketing | GenBoost | 89.53 ± 1.10 | 0.9003 ± 0.0152 | 7.76 |

## Aggregate 15-Dataset Summary (Nested 5-Fold HPO)

| Model | Mean Accuracy (%) | Mean AUC-ROC | Mean Rank (Acc) | Mean Rank (AUC) |
| --- | --- | --- | --- | --- |
| CART | 83.01% | 0.8461 | 4.73 | 5.00 |
| XGBoost | 86.35% | 0.9008 | 3.17 | 2.97 |
| LightGBM | 86.68% | 0.9025 | 2.53 | 2.83 |
| CatBoost | 86.87% | 0.9085 | 2.23 | 1.93 |
| GenBoost | 86.70% | 0.9065 | 2.33 | 2.27 |

- Friedman Acc (N=15): chi2 = 25.8658, p = 3.3679e-05 (Nemenyi CD = 1.5750)
- Friedman AUC (N=15): chi2 = 34.5724, p = 5.6862e-07 (Nemenyi CD = 1.5750)

### Post-Hoc vs GenBoost (Accuracy)
- GenBoost vs CART: rank_diff=+2.40 (sig=True), W=2.0, raw_p=0.0002, holm_p=0.0007
- GenBoost vs XGBoost: rank_diff=+0.83 (sig=False), W=25.0, raw_p=0.0843, holm_p=0.2529
- GenBoost vs LightGBM: rank_diff=+0.20 (sig=False), W=54.5, raw_p=0.7547, holm_p=1.0000
- GenBoost vs CatBoost: rank_diff=-0.10 (sig=False), W=46.0, raw_p=0.6832, holm_p=1.0000

### Post-Hoc vs GenBoost (AUC-ROC)
- GenBoost vs CART: rank_diff=+2.73 (sig=True), W=0.0, raw_p=0.0001, holm_p=0.0002
- GenBoost vs XGBoost: rank_diff=+0.70 (sig=False), W=28.0, raw_p=0.0730, holm_p=0.2190
- GenBoost vs LightGBM: rank_diff=+0.57 (sig=False), W=24.5, raw_p=0.0786, holm_p=0.2190
- GenBoost vs CatBoost: rank_diff=-0.33 (sig=False), W=37.0, raw_p=0.3305, holm_p=0.3305
