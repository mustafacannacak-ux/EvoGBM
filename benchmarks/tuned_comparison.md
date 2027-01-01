# Tuned Comparison

29 datasets, 5 outer folds, 20 settings per model and fold, up to 1000 trees with early stopping. The protocol is in `run_tuned_comparison.py`.

## Test loss of EvoGBM against each library

| Library | EvoGBM better | Mean change | 95% interval | Median change | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 19 of 29 | +1.5% | -11.9% to +25.2% | -1.9% | 0.0168 | 0.0415 |
| XGBoost | 22 of 29 | -2.1% | -13.8% to +14.2% | -1.8% | 0.0138 | 0.0415 |
| CatBoost | 13 of 29 | +2.8% | -8.0% to +20.2% | +0.3% | 0.8647 | 0.8647 |

Negative changes mean that EvoGBM has the lower loss.

## Mean ranks

| Group | Measure | EvoGBM | LightGBM | XGBoost | CatBoost |
| --- | --- | ---: | ---: | ---: | ---: |
| all | loss | 2.14 | 2.83 | 2.97 | 2.07 |
| all | AUC / accuracy / R² | 2.41 | 2.72 | 2.69 | 2.17 |
| binary | loss | 2.07 | 2.73 | 3.20 | 2.00 |
| binary | AUC / accuracy / R² | 2.43 | 2.73 | 2.73 | 2.10 |
| multiclass | loss | 2.29 | 2.86 | 2.71 | 2.14 |
| multiclass | AUC / accuracy / R² | 2.57 | 2.43 | 2.64 | 2.36 |
| regression | loss | 2.14 | 3.00 | 2.71 | 2.14 |
| regression | AUC / accuracy / R² | 2.21 | 3.00 | 2.64 | 2.14 |

## Test loss (log-loss or RMSE)

| Dataset | EvoGBM | LightGBM | XGBoost | CatBoost |
| --- | ---: | ---: | ---: | ---: |
| Titanic Survival | 0.4351 | 0.4337 | 0.4392 | 0.4410 |
| German Credit Risk | 0.5229 | 0.5050 | 0.5024 | 0.5063 |
| Breast Cancer (WDBC) | 0.0793 | 0.1005 | 0.1003 | 0.0913 |
| Banknote Auth. | 0.0033 | 0.0065 | 0.0101 | 0.0068 |
| Ionosphere Radar | 0.1783 | 0.2006 | 0.1969 | 0.2067 |
| Pima Diabetes | 0.4756 | 0.4867 | 0.4778 | 0.4705 |
| Synthetic XOR | 0.3019 | 0.3071 | 0.3133 | 0.2944 |
| Credit Approval | 0.3186 | 0.3247 | 0.3192 | 0.3194 |
| Adult Census | 0.3135 | 0.3109 | 0.3095 | 0.3091 |
| Heart Statlog | 0.4416 | 0.4415 | 0.4729 | 0.4271 |
| Sonar | 0.3459 | 0.3605 | 0.3698 | 0.3307 |
| Spambase | 0.1280 | 0.1282 | 0.1310 | 0.1251 |
| QSAR Biodeg. | 0.3020 | 0.3123 | 0.3151 | 0.3060 |
| Blood Transfusion | 0.4738 | 0.4778 | 0.4826 | 0.4736 |
| Bank Marketing | 0.2294 | 0.2265 | 0.2308 | 0.2288 |
| Iris | 0.1608 | 0.2936 | 0.1794 | 0.1664 |
| Wine Recognition | 0.0730 | 0.0580 | 0.0645 | 0.0856 |
| Optical Digits | 0.0626 | 0.0663 | 0.0785 | 0.0586 |
| Glass ID | 0.5689 | 0.6570 | 0.6375 | 0.5874 |
| Vehicle Sil. | 0.3725 | 0.4725 | 0.4624 | 0.4660 |
| Car Evaluation | 0.1226 | 0.0098 | 0.0235 | 0.0190 |
| Contraceptive (CMC) | 0.9039 | 0.9016 | 0.8989 | 0.8958 |
| California Housing | 0.5435 | 0.5314 | 0.5446 | 0.5340 |
| Diabetes Prog. | 54.8672 | 57.1562 | 55.8604 | 55.1594 |
| Concrete Strength | 4.2233 | 4.2181 | 4.0883 | 3.9499 |
| Energy Efficiency | 0.3653 | 0.3805 | 0.3601 | 0.3499 |
| Abalone Age | 2.0818 | 2.1391 | 2.1400 | 2.1473 |
| Auto MPG | 2.8310 | 2.8815 | 2.8327 | 2.8928 |
| Airfoil Noise | 1.3996 | 1.4979 | 1.4931 | 1.2962 |

## AUC, accuracy (%) or R²

| Dataset | EvoGBM | LightGBM | XGBoost | CatBoost |
| --- | ---: | ---: | ---: | ---: |
| Titanic Survival | 0.8577 | 0.8626 | 0.8604 | 0.8568 |
| German Credit Risk | 0.7648 | 0.7804 | 0.7829 | 0.7823 |
| Breast Cancer (WDBC) | 0.9956 | 0.9929 | 0.9931 | 0.9947 |
| Banknote Auth. | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Ionosphere Radar | 0.9769 | 0.9693 | 0.9723 | 0.9676 |
| Pima Diabetes | 0.8355 | 0.8250 | 0.8348 | 0.8409 |
| Synthetic XOR | 0.9219 | 0.9215 | 0.9176 | 0.9271 |
| Credit Approval | 0.9358 | 0.9380 | 0.9380 | 0.9364 |
| Adult Census | 0.9089 | 0.9109 | 0.9114 | 0.9110 |
| Heart Statlog | 0.8811 | 0.8817 | 0.8717 | 0.8781 |
| Sonar | 0.9423 | 0.9394 | 0.9239 | 0.9475 |
| Spambase | 0.9884 | 0.9883 | 0.9876 | 0.9889 |
| QSAR Biodeg. | 0.9373 | 0.9310 | 0.9312 | 0.9357 |
| Blood Transfusion | 0.7498 | 0.7384 | 0.7413 | 0.7560 |
| Bank Marketing | 0.9052 | 0.9097 | 0.9074 | 0.9095 |
| Iris | 95.3333 | 96.0000 | 94.6667 | 96.0000 |
| Wine Recognition | 98.3016 | 98.3175 | 98.3175 | 97.1746 |
| Optical Digits | 97.9969 | 98.0525 | 97.4960 | 98.3309 |
| Glass ID | 78.5382 | 77.5748 | 78.0509 | 77.1318 |
| Vehicle Sil. | 80.3787 | 75.6519 | 76.3620 | 76.3592 |
| Car Evaluation | 95.3702 | 99.8263 | 99.5371 | 99.6530 |
| Contraceptive (CMC) | 54.8516 | 54.0380 | 55.1233 | 56.5498 |
| California Housing | 0.7868 | 0.7962 | 0.7860 | 0.7942 |
| Diabetes Prog. | 0.4808 | 0.4349 | 0.4614 | 0.4766 |
| Concrete Strength | 0.9358 | 0.9359 | 0.9398 | 0.9438 |
| Energy Efficiency | 0.9987 | 0.9986 | 0.9987 | 0.9988 |
| Abalone Age | 0.5796 | 0.5563 | 0.5558 | 0.5529 |
| Auto MPG | 0.8658 | 0.8624 | 0.8669 | 0.8614 |
| Airfoil Noise | 0.9586 | 0.9522 | 0.9527 | 0.9640 |

## Trees after tuning

| Dataset | EvoGBM | LightGBM | XGBoost | CatBoost |
| --- | ---: | ---: | ---: | ---: |
| Titanic Survival | 57 | 42 | 66 | 127 |
| German Credit Risk | 48 | 114 | 80 | 193 |
| Breast Cancer (WDBC) | 241 | 167 | 133 | 146 |
| Banknote Auth. | 466 | 269 | 371 | 511 |
| Ionosphere Radar | 159 | 57 | 115 | 69 |
| Pima Diabetes | 48 | 57 | 50 | 50 |
| Synthetic XOR | 59 | 48 | 48 | 29 |
| Credit Approval | 109 | 96 | 68 | 93 |
| Adult Census | 116 | 64 | 218 | 199 |
| Heart Statlog | 32 | 34 | 76 | 69 |
| Sonar | 115 | 80 | 224 | 172 |
| Spambase | 505 | 152 | 296 | 494 |
| QSAR Biodeg. | 182 | 114 | 61 | 189 |
| Blood Transfusion | 46 | 17 | 42 | 43 |
| Bank Marketing | 122 | 160 | 110 | 256 |
| Iris | 189 | 254 | 200 | 379 |
| Wine Recognition | 409 | 285 | 199 | 519 |
| Optical Digits | 428 | 439 | 615 | 918 |
| Glass ID | 134 | 46 | 93 | 210 |
| Vehicle Sil. | 487 | 110 | 224 | 375 |
| Car Evaluation | 272 | 234 | 653 | 667 |
| Contraceptive (CMC) | 119 | 49 | 107 | 258 |
| California Housing | 484 | 206 | 323 | 597 |
| Diabetes Prog. | 57 | 43 | 58 | 109 |
| Concrete Strength | 770 | 344 | 552 | 633 |
| Energy Efficiency | 739 | 352 | 321 | 597 |
| Abalone Age | 243 | 95 | 97 | 287 |
| Auto MPG | 69 | 60 | 77 | 257 |
| Airfoil Noise | 963 | 731 | 667 | 958 |

## Tuning and refit per fold (s, one thread)

| Dataset | EvoGBM | LightGBM | XGBoost | CatBoost |
| --- | ---: | ---: | ---: | ---: |
| Titanic Survival | 29 | 2 | 3 | 478 |
| German Credit Risk | 33 | 3 | 4 | 538 |
| Breast Cancer (WDBC) | 36 | 2 | 4 | 121 |
| Banknote Auth. | 129 | 5 | 5 | 52 |
| Ionosphere Radar | 23 | 2 | 4 | 83 |
| Pima Diabetes | 17 | 1 | 2 | 14 |
| Synthetic XOR | 19 | 1 | 1 | 10 |
| Credit Approval | 28 | 2 | 3 | 453 |
| Adult Census | 72 | 4 | 6 | 496 |
| Heart Statlog | 12 | 1 | 2 | 9 |
| Sonar | 20 | 1 | 4 | 118 |
| Spambase | 274 | 11 | 24 | 342 |
| QSAR Biodeg. | 42 | 2 | 5 | 68 |
| Blood Transfusion | 13 | 1 | 1 | 7 |
| Bank Marketing | 68 | 4 | 6 | 507 |
| Iris | 85 | 2 | 2 | 16 |
| Wine Recognition | 128 | 4 | 3 | 143 |
| Optical Digits | 1460 | 78 | 63 | 865 |
| Glass ID | 117 | 2 | 5 | 144 |
| Vehicle Sil. | 202 | 5 | 9 | 161 |
| Car Evaluation | 501 | 22 | 33 | 2771 |
| Contraceptive (CMC) | 105 | 3 | 5 | 586 |
| California Housing | 100 | 4 | 9 | 77 |
| Diabetes Prog. | 11 | 1 | 2 | 13 |
| Concrete Strength | 142 | 5 | 9 | 79 |
| Energy Efficiency | 106 | 4 | 6 | 16 |
| Abalone Age | 82 | 3 | 5 | 757 |
| Auto MPG | 20 | 1 | 2 | 581 |
| Airfoil Noise | 225 | 8 | 10 | 26 |
