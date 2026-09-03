# EvoBoost Multi-Dataset Benchmark Results

| Dataset | Task | Model | Accuracy | AUC-ROC | Time (s) | R2 Score | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Titanic Survival | classification | Baseline CART (DecisionTree) | 83.23% | 0.8654 | 0.001 | nan | nan |
| Titanic Survival | classification | XGBoost | 82.93% | 0.8971 | 0.077 | nan | nan |
| Titanic Survival | classification | LightGBM | 83.23% | 0.8900 | 1.300 | nan | nan |
| Titanic Survival | classification | CatBoost | 82.62% | 0.8714 | 0.178 | nan | nan |
| Titanic Survival | classification | EvoBoost Oblique (Ours) | 84.15% | 0.8847 | 3.236 | nan | nan |
| German Credit (Risk) | classification | Baseline CART (DecisionTree) | 76.00% | 0.7545 | 0.002 | nan | nan |
| German Credit (Risk) | classification | XGBoost | 76.80% | 0.7872 | 0.041 | nan | nan |
| German Credit (Risk) | classification | LightGBM | 75.20% | 0.7928 | 0.110 | nan | nan |
| German Credit (Risk) | classification | CatBoost | 75.20% | 0.7924 | 0.141 | nan | nan |
| German Credit (Risk) | classification | EvoBoost Oblique (Ours) | 71.20% | 0.7623 | 1.515 | nan | nan |
| Breast Cancer Diagnostic | classification | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.003 | nan | nan |
| Breast Cancer Diagnostic | classification | XGBoost | 95.10% | 0.9941 | 0.016 | nan | nan |
| Breast Cancer Diagnostic | classification | LightGBM | 95.80% | 0.9931 | 0.007 | nan | nan |
| Breast Cancer Diagnostic | classification | CatBoost | 95.80% | 0.9956 | 0.050 | nan | nan |
| Breast Cancer Diagnostic | classification | EvoBoost Oblique (Ours) | 96.50% | 0.9966 | 0.924 | nan | nan |
| Synthetic Non-Linear XOR | classification | Baseline CART (DecisionTree) | 88.33% | 0.9022 | 0.001 | nan | nan |
| Synthetic Non-Linear XOR | classification | XGBoost | 91.00% | 0.9225 | 0.006 | nan | nan |
| Synthetic Non-Linear XOR | classification | LightGBM | 91.00% | 0.9169 | 0.006 | nan | nan |
| Synthetic Non-Linear XOR | classification | CatBoost | 91.00% | 0.9205 | 0.035 | nan | nan |
| Synthetic Non-Linear XOR | classification | EvoBoost Oblique (Ours) | 90.67% | 0.9165 | 1.025 | nan | nan |
| Pima Indians Diabetes | classification | Baseline CART (DecisionTree) | 79.17% | 0.7832 | 0.002 | nan | nan |
| Pima Indians Diabetes | classification | XGBoost | 76.56% | 0.8254 | 0.010 | nan | nan |
| Pima Indians Diabetes | classification | LightGBM | 75.00% | 0.8399 | 0.006 | nan | nan |
| Pima Indians Diabetes | classification | CatBoost | 75.00% | 0.8265 | 0.036 | nan | nan |
| Pima Indians Diabetes | classification | EvoBoost Oblique (Ours) | 73.96% | 0.8122 | 0.950 | nan | nan |
| California Housing | regression | Baseline CART (DecisionTree) | nan | nan | 0.004 | 0.5730 | 0.7701 |
| California Housing | regression | XGBoost | nan | nan | 0.008 | 0.7283 | 0.6143 |
| California Housing | regression | LightGBM | nan | nan | 0.007 | 0.7362 | 0.6053 |
| California Housing | regression | CatBoost | nan | nan | 0.041 | 0.6721 | 0.6749 |
| California Housing | regression | EvoBoost Regressor (Ours) | nan | nan | 1.224 | 0.7000 | 0.6454 |
