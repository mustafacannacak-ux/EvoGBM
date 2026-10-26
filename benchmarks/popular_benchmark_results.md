# EvoBoost Multi-Dataset Benchmark Results

| Dataset | Task | Model | Accuracy | AUC-ROC | Time (s) | R2 Score | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Titanic Survival | classification | Baseline CART (DecisionTree) | 83.23% | 0.8654 | 0.001 | nan | nan |
| Titanic Survival | classification | XGBoost | 82.93% | 0.8971 | 0.071 | nan | nan |
| Titanic Survival | classification | LightGBM | 83.23% | 0.8900 | 1.258 | nan | nan |
| Titanic Survival | classification | CatBoost | 82.62% | 0.8714 | 0.206 | nan | nan |
| Titanic Survival | classification | EvoBoost Oblique (Ours) | 85.37% | 0.8832 | 3.175 | nan | nan |
| German Credit (Risk) | classification | Baseline CART (DecisionTree) | 76.00% | 0.7545 | 0.002 | nan | nan |
| German Credit (Risk) | classification | XGBoost | 76.80% | 0.7872 | 0.008 | nan | nan |
| German Credit (Risk) | classification | LightGBM | 75.20% | 0.7928 | 0.007 | nan | nan |
| German Credit (Risk) | classification | CatBoost | 75.20% | 0.7924 | 0.045 | nan | nan |
| German Credit (Risk) | classification | EvoBoost Oblique (Ours) | 76.40% | 0.7655 | 0.561 | nan | nan |
| Breast Cancer Diagnostic | classification | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.004 | nan | nan |
| Breast Cancer Diagnostic | classification | XGBoost | 95.10% | 0.9941 | 0.014 | nan | nan |
| Breast Cancer Diagnostic | classification | LightGBM | 95.80% | 0.9931 | 0.006 | nan | nan |
| Breast Cancer Diagnostic | classification | CatBoost | 95.80% | 0.9956 | 0.048 | nan | nan |
| Breast Cancer Diagnostic | classification | EvoBoost Oblique (Ours) | 96.50% | 0.9960 | 0.474 | nan | nan |
| Banknote Authentication | classification | Baseline CART (DecisionTree) | 98.54% | 0.9849 | 0.002 | nan | nan |
| Banknote Authentication | classification | XGBoost | 99.13% | 0.9997 | 0.005 | nan | nan |
| Banknote Authentication | classification | LightGBM | 99.42% | 0.9996 | 0.006 | nan | nan |
| Banknote Authentication | classification | CatBoost | 97.38% | 0.9970 | 0.035 | nan | nan |
| Banknote Authentication | classification | EvoBoost Oblique (Ours) | 99.71% | 1.0000 | 0.506 | nan | nan |
| Ionosphere Radar | classification | Baseline CART (DecisionTree) | 88.64% | 0.8253 | 0.003 | nan | nan |
| Ionosphere Radar | classification | XGBoost | 93.18% | 0.9408 | 0.017 | nan | nan |
| Ionosphere Radar | classification | LightGBM | 93.18% | 0.9540 | 0.006 | nan | nan |
| Ionosphere Radar | classification | CatBoost | 92.05% | 0.9593 | 0.061 | nan | nan |
| Ionosphere Radar | classification | EvoBoost Oblique (Ours) | 95.45% | 0.9554 | 0.527 | nan | nan |
| Synthetic Non-Linear XOR | classification | Baseline CART (DecisionTree) | 88.33% | 0.9022 | 0.001 | nan | nan |
| Synthetic Non-Linear XOR | classification | XGBoost | 91.00% | 0.9225 | 0.009 | nan | nan |
| Synthetic Non-Linear XOR | classification | LightGBM | 91.00% | 0.9169 | 0.006 | nan | nan |
| Synthetic Non-Linear XOR | classification | CatBoost | 91.00% | 0.9205 | 0.036 | nan | nan |
| Synthetic Non-Linear XOR | classification | EvoBoost Oblique (Ours) | 91.00% | 0.9215 | 0.531 | nan | nan |
| Pima Indians Diabetes | classification | Baseline CART (DecisionTree) | 79.17% | 0.7832 | 0.002 | nan | nan |
| Pima Indians Diabetes | classification | XGBoost | 76.56% | 0.8254 | 0.009 | nan | nan |
| Pima Indians Diabetes | classification | LightGBM | 75.00% | 0.8399 | 0.006 | nan | nan |
| Pima Indians Diabetes | classification | CatBoost | 75.00% | 0.8265 | 0.035 | nan | nan |
| Pima Indians Diabetes | classification | EvoBoost Oblique (Ours) | 72.40% | 0.8300 | 0.473 | nan | nan |
| California Housing | regression | Baseline CART (DecisionTree) | nan | nan | 0.004 | 0.5730 | 0.7701 |
| California Housing | regression | XGBoost | nan | nan | 0.010 | 0.7283 | 0.6143 |
| California Housing | regression | LightGBM | nan | nan | 0.007 | 0.7362 | 0.6053 |
| California Housing | regression | CatBoost | nan | nan | 0.037 | 0.6721 | 0.6749 |
| California Housing | regression | EvoBoost Regressor (Ours) | nan | nan | 0.637 | 0.7516 | 0.5873 |
| Diabetes Progression (Reg) | regression | Baseline CART (DecisionTree) | nan | nan | 0.001 | 0.2826 | 62.9819 |
| Diabetes Progression (Reg) | regression | XGBoost | nan | nan | 0.010 | 0.4650 | 54.3887 |
| Diabetes Progression (Reg) | regression | LightGBM | nan | nan | 0.005 | 0.4707 | 54.0994 |
| Diabetes Progression (Reg) | regression | CatBoost | nan | nan | 0.033 | 0.5103 | 52.0391 |
| Diabetes Progression (Reg) | regression | EvoBoost Regressor (Ours) | nan | nan | 0.522 | 0.5261 | 51.1888 |
