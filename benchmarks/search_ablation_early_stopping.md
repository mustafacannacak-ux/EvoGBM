# Search Ablation

Means over 5 repetitions of 5-fold cross-validation. Both searches use 816 fitness evaluations per tree.
Up to 300 trees, stopped on 20% of the training fold.

## Test loss, 29 datasets

| First | Second | First is better | Mean change | Median change | p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| genetic, two features | genetic, one feature | 24 of 29 | -6.12% | -1.31% | 0.0006 | 0.0022 |
| random, two features | random, one feature | 24 of 29 | -5.50% | -1.24% | 0.0010 | 0.0029 |
| genetic, two features | random, two features | 14 of 29 | -0.33% | +0.19% | 0.7819 | 1.0000 |
| genetic, one feature | random, one feature | 11 of 29 | +0.33% | +0.30% | 0.7819 | 1.0000 |

## Final training loss, 29 datasets

| First | Second | First is better | Mean change | Median change | p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| genetic, two features | genetic, one feature | 27 of 29 | -17.68% | -7.00% | 0.0000 | 0.0000 |
| random, two features | random, one feature | 24 of 29 | -11.42% | -6.86% | 0.0001 | 0.0001 |
| genetic, two features | random, two features | 29 of 29 | -19.56% | -17.56% | 0.0000 | 0.0000 |
| genetic, one feature | random, one feature | 27 of 29 | -13.44% | -13.40% | 0.0000 | 0.0000 |

Changes are relative to the second variant; negative means the first one has the lower loss.
Test loss is log-loss for classification and RMSE for regression.

## Scores per dataset

| Dataset | Score | genetic, two features | genetic, one feature | random, two features | random, one feature |
| --- | --- | ---: | ---: | ---: | ---: |
| *Median rounds* | | 108 | 109 | 125 | 141 |
| Titanic Survival | AUC | 0.8537 | 0.8550 | 0.8555 | 0.8547 |
| German Credit Risk | AUC | 0.7668 | 0.7650 | 0.7634 | 0.7671 |
| Breast Cancer (WDBC) | AUC | 0.9946 | 0.9938 | 0.9948 | 0.9940 |
| Banknote Auth. | AUC | 1.0000 | 0.9999 | 1.0000 | 1.0000 |
| Ionosphere Radar | AUC | 0.9713 | 0.9674 | 0.9739 | 0.9686 |
| Pima Diabetes | AUC | 0.8316 | 0.8313 | 0.8329 | 0.8320 |
| Synthetic XOR | AUC | 0.9226 | 0.9235 | 0.9214 | 0.9233 |
| Credit Approval | AUC | 0.9369 | 0.9380 | 0.9383 | 0.9387 |
| Adult Census | AUC | 0.9061 | 0.9067 | 0.9060 | 0.9054 |
| Heart Statlog | AUC | 0.8954 | 0.8926 | 0.9013 | 0.8953 |
| Sonar | AUC | 0.9324 | 0.9347 | 0.9265 | 0.9358 |
| Spambase | AUC | 0.9879 | 0.9875 | 0.9867 | 0.9864 |
| QSAR Biodeg. | AUC | 0.9325 | 0.9287 | 0.9325 | 0.9287 |
| Blood Transfusion | AUC | 0.7419 | 0.7334 | 0.7448 | 0.7363 |
| Bank Marketing | AUC | 0.9029 | 0.9020 | 0.9025 | 0.9021 |
| Rotated Diagonal | AUC | 0.9564 | 0.9537 | 0.9562 | 0.9542 |
| Iris | Accuracy (%) | 95.47 | 95.07 | 95.73 | 95.33 |
| Wine Recognition | Accuracy (%) | 97.42 | 97.09 | 97.87 | 97.31 |
| Optical Digits | Accuracy (%) | 97.37 | 97.11 | 97.52 | 97.13 |
| Glass ID | Accuracy (%) | 77.50 | 79.36 | 77.40 | 78.34 |
| Vehicle Sil. | Accuracy (%) | 79.12 | 76.90 | 79.17 | 76.57 |
| Car Evaluation | Accuracy (%) | 94.11 | 93.59 | 93.74 | 93.36 |
| Contraceptive (CMC) | Accuracy (%) | 55.19 | 54.83 | 55.37 | 54.96 |
| California Housing | R² | 0.7703 | 0.7600 | 0.7666 | 0.7579 |
| Diabetes Prog. | R² | 0.4367 | 0.4210 | 0.4527 | 0.4413 |
| Concrete Strength | R² | 0.9248 | 0.9250 | 0.9202 | 0.9183 |
| Energy Efficiency | R² | 0.9981 | 0.9982 | 0.9980 | 0.9981 |
| Abalone Age | R² | 0.5679 | 0.5431 | 0.5728 | 0.5469 |
| Auto MPG | R² | 0.8536 | 0.8526 | 0.8579 | 0.8550 |
| Airfoil Noise | R² | 0.9369 | 0.9245 | 0.9220 | 0.9132 |
