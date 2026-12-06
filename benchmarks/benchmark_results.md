# GenBoost Comparative Benchmark Results

| Dataset | Model | Accuracy | AUC-ROC | Time (s) |
| --- | --- | --- | --- | --- |
| Breast Cancer | Baseline DecisionTree | 93.71% | 0.9186 | 0.003 |
| Breast Cancer | XGBoost | 95.10% | 0.9941 | 0.300 |
| Breast Cancer | LightGBM | 95.80% | 0.9933 | 1.497 |
| Breast Cancer | CatBoost | 95.80% | 0.9956 | 0.215 |
| Breast Cancer | GenBoost (Proposed) | 96.50% | 0.9966 | 0.924 |
| Synthetic Non-Linear XOR | Baseline DecisionTree | 53.60% | 0.5628 | 0.001 |
| Synthetic Non-Linear XOR | XGBoost | 89.60% | 0.9110 | 0.461 |
| Synthetic Non-Linear XOR | LightGBM | 90.40% | 0.9115 | 0.394 |
| Synthetic Non-Linear XOR | CatBoost | 89.20% | 0.9155 | 0.084 |
| Synthetic Non-Linear XOR | GenBoost (Proposed) | 90.67% | 0.9165 | 1.025 |

*Note: Experiments evaluated under identical hardware conditions across stratified splits.*
