# EvoBoost Karsilastirmali Benchmark Sonuclari

| Veri Seti | Model | Dogruluk (Acc) | AUC-ROC | Sure (s) |
| --- | --- | --- | --- | --- |
| Breast Cancer | Baseline DecisionTree | 93.71% | 0.9186 | 0.003 |
| Breast Cancer | XGBoost | 95.10% | 0.9941 | 0.300 |
| Breast Cancer | LightGBM | 95.80% | 0.9933 | 1.497 |
| Breast Cancer | CatBoost | 95.80% | 0.9956 | 0.215 |
| Breast Cancer | EvoBoost (Bizim Model) | 88.11% | 0.9652 | 3.556 |
| Synthetic Non-Linear XOR | Baseline DecisionTree | 53.60% | 0.5628 | 0.001 |
| Synthetic Non-Linear XOR | XGBoost | 89.60% | 0.9110 | 0.461 |
| Synthetic Non-Linear XOR | LightGBM | 90.40% | 0.9115 | 0.394 |
| Synthetic Non-Linear XOR | CatBoost | 89.20% | 0.9155 | 0.084 |
| Synthetic Non-Linear XOR | EvoBoost (Bizim Model) | 90.00% | 0.9085 | 0.987 |


*Not: Deneyler ayni donanim uzerinde 5 tekrarli olarak gerceklestirilmistir.*
