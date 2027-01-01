# Search Ablation

Means over 5 repetitions of 5-fold cross-validation. Both searches use 816 fitness evaluations per tree.
30 trees per class and model.

## Test loss, 29 datasets

| First | Second | First is better | Mean change | Median change | p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| genetic, two features | genetic, one feature | 26 of 29 | -5.05% | -2.55% | 0.0000 | 0.0000 |
| random, two features | random, one feature | 24 of 29 | -3.29% | -1.34% | 0.0013 | 0.0013 |
| genetic, two features | random, two features | 26 of 29 | -9.00% | -5.89% | 0.0000 | 0.0000 |
| genetic, one feature | random, one feature | 26 of 29 | -7.31% | -3.92% | 0.0000 | 0.0000 |

## Final training loss, 29 datasets

| First | Second | First is better | Mean change | Median change | p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| genetic, two features | genetic, one feature | 28 of 29 | -8.65% | -8.11% | 0.0000 | 0.0000 |
| random, two features | random, one feature | 26 of 29 | -4.49% | -3.54% | 0.0001 | 0.0001 |
| genetic, two features | random, two features | 29 of 29 | -21.72% | -18.34% | 0.0000 | 0.0000 |
| genetic, one feature | random, one feature | 29 of 29 | -18.16% | -15.29% | 0.0000 | 0.0000 |

Changes are relative to the second variant; negative means the first one has the lower loss.
Test loss is log-loss for classification and RMSE for regression.

## Scores per dataset

| Dataset | Score | genetic, two features | genetic, one feature | random, two features | random, one feature |
| --- | --- | ---: | ---: | ---: | ---: |
| Titanic Survival | AUC | 0.8580 | 0.8549 | 0.8505 | 0.8469 |
| German Credit Risk | AUC | 0.7668 | 0.7648 | 0.7693 | 0.7663 |
| Breast Cancer (WDBC) | AUC | 0.9938 | 0.9931 | 0.9930 | 0.9915 |
| Banknote Auth. | AUC | 1.0000 | 0.9994 | 0.9999 | 0.9990 |
| Ionosphere Radar | AUC | 0.9721 | 0.9654 | 0.9652 | 0.9563 |
| Pima Diabetes | AUC | 0.8356 | 0.8339 | 0.8332 | 0.8334 |
| Synthetic XOR | AUC | 0.9229 | 0.9264 | 0.9220 | 0.9210 |
| Credit Approval | AUC | 0.9355 | 0.9361 | 0.9351 | 0.9360 |
| Adult Census | AUC | 0.9040 | 0.9026 | 0.9005 | 0.8989 |
| Heart Statlog | AUC | 0.8998 | 0.8937 | 0.9054 | 0.8945 |
| Sonar | AUC | 0.9279 | 0.9244 | 0.9001 | 0.9102 |
| Spambase | AUC | 0.9747 | 0.9732 | 0.9713 | 0.9676 |
| QSAR Biodeg. | AUC | 0.9232 | 0.9193 | 0.9175 | 0.9136 |
| Blood Transfusion | AUC | 0.7431 | 0.7391 | 0.7491 | 0.7443 |
| Bank Marketing | AUC | 0.9002 | 0.8987 | 0.8959 | 0.8921 |
| Rotated Diagonal | AUC | 0.9564 | 0.9516 | 0.9563 | 0.9522 |
| Iris | Accuracy (%) | 96.00 | 96.00 | 95.87 | 96.27 |
| Wine Recognition | Accuracy (%) | 97.76 | 97.42 | 97.98 | 97.54 |
| Optical Digits | Accuracy (%) | 94.85 | 94.02 | 92.94 | 92.12 |
| Glass ID | Accuracy (%) | 76.57 | 75.36 | 74.51 | 74.61 |
| Vehicle Sil. | Accuracy (%) | 75.27 | 72.27 | 73.52 | 70.76 |
| Car Evaluation | Accuracy (%) | 90.90 | 88.13 | 89.80 | 88.15 |
| Contraceptive (CMC) | Accuracy (%) | 56.31 | 55.82 | 55.94 | 55.22 |
| California Housing | R² | 0.7471 | 0.7247 | 0.7233 | 0.6901 |
| Diabetes Prog. | R² | 0.4572 | 0.4428 | 0.4631 | 0.4601 |
| Concrete Strength | R² | 0.8692 | 0.8620 | 0.8390 | 0.8327 |
| Energy Efficiency | R² | 0.9955 | 0.9953 | 0.9903 | 0.9914 |
| Abalone Age | R² | 0.5723 | 0.5342 | 0.5663 | 0.5164 |
| Auto MPG | R² | 0.8627 | 0.8613 | 0.8579 | 0.8583 |
| Airfoil Noise | R² | 0.8376 | 0.8162 | 0.7774 | 0.7522 |
