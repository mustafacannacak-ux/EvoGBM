# All-30-Dataset SHAP vs. GenBoost Oblique Structural Gain Summary

| Dataset | Slug | Task | d | n_test | Spearman rho | p-value | Top-k Overlap |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Titanic Survival | titanic | binary | 7 | 328 | 0.821 | 2.3449e-02 | 3/3 |
| German Credit Risk | german_credit | binary | 20 | 250 | 0.630 | 2.9050e-03 | 2/3 |
| Breast Cancer (WDBC) | wdbc | binary | 30 | 143 | 0.931 | 9.6188e-14 | 2/3 |
| Banknote Auth. | banknote | binary | 4 | 343 | 1.000 | <1e-15 | 3/3 |
| Ionosphere Radar | ionosphere | binary | 34 | 88 | 0.880 | 7.1825e-12 | 1/3 |
| Pima Diabetes | pima | binary | 8 | 192 | 0.952 | 2.6040e-04 | 2/3 |
| Synthetic XOR | synthetic_xor | binary | 2 | 300 | 1.000 | -- | 2/2 |
| Credit Approval | credit_approval | binary | 15 | 173 | 0.893 | 7.4947e-06 | 2/3 |
| Adult Census | adult | binary | 14 | 750 | 0.833 | 2.1655e-04 | 1/3 |
| Heart Statlog | heart_statlog | binary | 13 | 68 | 0.989 | 1.7507e-10 | 3/3 |
| Sonar | sonar | binary | 60 | 52 | 0.926 | <1e-15 | 3/3 |
| Spambase | spambase | binary | 57 | 1151 | 0.868 | <1e-15 | 3/3 |
| QSAR Biodeg. | qsar_biodeg | binary | 41 | 264 | 0.849 | 2.1936e-12 | 2/3 |
| Blood Transfusion | blood_transfusion | binary | 4 | 187 | 0.800 | 2.0000e-01 | 3/3 |
| Bank Marketing | bank_marketing | binary | 16 | 750 | 0.803 | 1.8052e-04 | 2/3 |
| Rotated Diagonal | rotated_diagonal | ablation | 2 | 375 | 1.000 | -- | 2/2 |
| Iris | iris | multiclass | 4 | 38 | 1.000 | <1e-15 | 3/3 |
| Wine Recognition | wine | multiclass | 13 | 45 | 0.967 | 7.0641e-08 | 3/3 |
| Optical Digits | digits | multiclass | 64 | 450 | 0.889 | <1e-15 | 3/3 |
| Glass ID | glass | multiclass | 9 | 54 | 0.883 | 1.5905e-03 | 2/3 |
| Vehicle Sil. | vehicle | multiclass | 18 | 212 | 0.955 | 7.8784e-10 | 2/3 |
| Car Evaluation | car_eval | multiclass | 6 | 432 | 1.000 | <1e-15 | 3/3 |
| Contraceptive (CMC) | cmc | multiclass | 9 | 369 | 0.850 | 3.7048e-03 | 3/3 |
| California Housing | california_housing | regression | 8 | 625 | 0.929 | 8.6297e-04 | 3/3 |
| Diabetes Prog. | diabetes_reg | regression | 10 | 111 | 0.709 | 2.1666e-02 | 3/3 |
| Concrete Strength | concrete | regression | 8 | 258 | 0.952 | 2.6040e-04 | 3/3 |
| Energy Efficiency | energy_heat | regression | 8 | 192 | 0.357 | 3.8512e-01 | 1/3 |
| Abalone Age | abalone | regression | 8 | 1045 | 0.929 | 8.6297e-04 | 3/3 |
| Auto MPG | auto_mpg | regression | 7 | 100 | 0.893 | 6.8072e-03 | 2/3 |
| Airfoil Noise | airfoil | regression | 5 | 376 | 1.000 | <1e-15 | 3/3 |
