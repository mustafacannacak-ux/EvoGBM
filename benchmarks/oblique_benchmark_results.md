# EvoBoost Oblique vs Axis-Aligned GBDT Benchmark Results

| Dataset | Model | Accuracy | AUC-ROC | Time (s) |
| --- | --- | --- | --- | --- |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | Baseline CART (DecisionTree) | 92.80% | 0.9340 | 0.001 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | XGBoost (Axis-Aligned) | 93.07% | 0.9513 | 0.069 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | LightGBM (Axis-Aligned) | 92.80% | 0.9547 | 1.277 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | EvoBoost (Standard Axis-Aligned) | 92.53% | 0.9573 | 2.432 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | EvoBoost OBLIQUE (Tilted Split) | 94.93% | 0.9434 | 2.520 |
| 2. Breast Cancer (30 Features) | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.004 |
| 2. Breast Cancer (30 Features) | XGBoost (Axis-Aligned) | 95.10% | 0.9941 | 0.019 |
| 2. Breast Cancer (30 Features) | LightGBM (Axis-Aligned) | 95.80% | 0.9931 | 0.008 |
| 2. Breast Cancer (30 Features) | EvoBoost (Standard Axis-Aligned) | 96.50% | 0.9952 | 0.308 |
| 2. Breast Cancer (30 Features) | EvoBoost OBLIQUE (Tilted Split) | 95.80% | 0.9964 | 0.359 |
| 3. Titanic Survival | Baseline CART (DecisionTree) | 83.23% | 0.8654 | 0.001 |
| 3. Titanic Survival | XGBoost (Axis-Aligned) | 82.93% | 0.8971 | 0.008 |
| 3. Titanic Survival | LightGBM (Axis-Aligned) | 83.23% | 0.8900 | 0.007 |
| 3. Titanic Survival | EvoBoost (Standard Axis-Aligned) | 84.15% | 0.8796 | 0.292 |
| 3. Titanic Survival | EvoBoost OBLIQUE (Tilted Split) | 84.45% | 0.8909 | 0.346 |
