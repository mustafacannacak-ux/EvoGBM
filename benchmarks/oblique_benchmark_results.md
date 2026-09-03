# EvoBoost Oblique (Egik) Karar Agaclari Karsilastirma Sonuclari

| Veri Seti | Model | Dogruluk (Acc) | AUC-ROC | Sure (s) |
| --- | --- | --- | --- | --- |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | Baseline CART (DecisionTree) | 92.80% | 0.9340 | 0.001 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | XGBoost (Axis-Aligned) | 93.07% | 0.9513 | 0.070 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | LightGBM (Axis-Aligned) | 92.80% | 0.9547 | 1.325 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | EvoBoost (Standart Axis-Aligned) | 92.53% | 0.9593 | 2.246 |
| 1. Rotated Diagonal (x1 + 1.5*x2 > 0) | EvoBoost OBLIQUE (Eğik Ağaç) | 94.93% | 0.9567 | 1.858 |
| 2. Breast Cancer (30 Nitelik) | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.003 |
| 2. Breast Cancer (30 Nitelik) | XGBoost (Axis-Aligned) | 95.10% | 0.9941 | 0.015 |
| 2. Breast Cancer (30 Nitelik) | LightGBM (Axis-Aligned) | 95.80% | 0.9931 | 0.007 |
| 2. Breast Cancer (30 Nitelik) | EvoBoost (Standart Axis-Aligned) | 88.81% | 0.9618 | 0.323 |
| 2. Breast Cancer (30 Nitelik) | EvoBoost OBLIQUE (Eğik Ağaç) | 93.01% | 0.9760 | 0.526 |
| 3. Titanic Survival | Baseline CART (DecisionTree) | 83.23% | 0.8654 | 0.001 |
| 3. Titanic Survival | XGBoost (Axis-Aligned) | 82.93% | 0.8971 | 0.011 |
| 3. Titanic Survival | LightGBM (Axis-Aligned) | 83.23% | 0.8900 | 0.006 |
| 3. Titanic Survival | EvoBoost (Standart Axis-Aligned) | 81.10% | 0.8587 | 0.448 |
| 3. Titanic Survival | EvoBoost OBLIQUE (Eğik Ağaç) | 82.93% | 0.8722 | 0.672 |
