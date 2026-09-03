# EvoBoost Populer Veri Setleri Karsilastirmali Benchmark Sonuclari

| Veri Seti | Gorev | Model | Dogruluk / R2 | AUC / RMSE | Sure (s) |
| --- | --- | --- | --- | --- | --- |
| Titanic Survival | Siniflandirma | Baseline CART (DecisionTree) | 83.23% | 0.8654 | 0.001 |
| Titanic Survival | Siniflandirma | XGBoost | 82.93% | 0.8971 | 0.075 |
| Titanic Survival | Siniflandirma | LightGBM | 83.23% | 0.8900 | 1.400 |
| Titanic Survival | Siniflandirma | CatBoost | 82.62% | 0.8714 | 0.232 |
| Titanic Survival | Siniflandirma | EvoBoost (Bizim Model) | 80.79% | 0.8610 | 1.983 |
| German Credit (Risk) | Siniflandirma | Baseline CART (DecisionTree) | 76.00% | 0.7545 | 0.002 |
| German Credit (Risk) | Siniflandirma | XGBoost | 76.80% | 0.7872 | 0.007 |
| German Credit (Risk) | Siniflandirma | LightGBM | 75.20% | 0.7928 | 0.006 |
| German Credit (Risk) | Siniflandirma | CatBoost | 75.20% | 0.7924 | 0.040 |
| German Credit (Risk) | Siniflandirma | EvoBoost (Bizim Model) | 72.00% | 0.7404 | 0.395 |
| Pima Indians Diabetes | Siniflandirma | Baseline CART (DecisionTree) | 79.17% | 0.7832 | 0.001 |
| Pima Indians Diabetes | Siniflandirma | XGBoost | 76.56% | 0.8254 | 0.006 |
| Pima Indians Diabetes | Siniflandirma | LightGBM | 75.00% | 0.8399 | 0.006 |
| Pima Indians Diabetes | Siniflandirma | CatBoost | 75.00% | 0.8265 | 0.040 |
| Pima Indians Diabetes | Siniflandirma | EvoBoost (Bizim Model) | 66.15% | 0.6494 | 0.321 |
| Breast Cancer Diagnostic | Siniflandirma | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.003 |
| Breast Cancer Diagnostic | Siniflandirma | XGBoost | 95.10% | 0.9941 | 0.013 |
| Breast Cancer Diagnostic | Siniflandirma | LightGBM | 95.80% | 0.9931 | 0.006 |
| Breast Cancer Diagnostic | Siniflandirma | CatBoost | 95.80% | 0.9956 | 0.048 |
| Breast Cancer Diagnostic | Siniflandirma | EvoBoost (Bizim Model) | 93.01% | 0.9786 | 0.292 |
| Synthetic Non-Linear XOR | Siniflandirma | Baseline CART (DecisionTree) | 88.33% | 0.9022 | 0.001 |
| Synthetic Non-Linear XOR | Siniflandirma | XGBoost | 91.00% | 0.9225 | 0.007 |
| Synthetic Non-Linear XOR | Siniflandirma | LightGBM | 91.00% | 0.9169 | 0.005 |
| Synthetic Non-Linear XOR | Siniflandirma | CatBoost | 91.00% | 0.9205 | 0.033 |
| Synthetic Non-Linear XOR | Siniflandirma | EvoBoost (Bizim Model) | 91.00% | 0.9137 | 0.350 |
| California Housing | Regresyon | Baseline CART (DecisionTree) | R2: 0.5730 | RMSE: 0.7701 | 0.004 |
| California Housing | Regresyon | XGBoost | R2: 0.7283 | RMSE: 0.6143 | 0.009 |
| California Housing | Regresyon | LightGBM | R2: 0.7362 | RMSE: 0.6053 | 0.006 |
| California Housing | Regresyon | CatBoost | R2: 0.6721 | RMSE: 0.6749 | 0.036 |
| California Housing | Regresyon | EvoBoost Regressor | R2: 0.2558 | RMSE: 1.0167 | 0.406 |


*Not: Deneyler ayni donanim uzerinde 5 farkli gercek dunya tabuler veri setinde ve 1 sentetik etkilesim veri setinde gerceklestirilmistir.*
