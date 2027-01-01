# EvoGBM Sensitivity Studies

## Part A: Per-Node Categorical Smoothing Parameter (alpha_k) Sensitivity

| Configuration | Titanic Acc (%) | Titanic AUC-ROC | German Credit Acc (%) | German Credit AUC-ROC |
| --- | --- | --- | --- | --- |
| Fixed alpha = 1.0 | 80.14 ± 1.49 | 0.8549 ± 0.0208 | 73.60 ± 0.80 | 0.7663 ± 0.0278 |
| Fixed alpha = 4.0 | 80.06 ± 2.37 | 0.8536 ± 0.0255 | 75.10 ± 1.36 | 0.7697 ± 0.0356 |
| Evolved [0.1, 4.0] | 79.98 ± 1.72 | 0.8548 ± 0.0198 | 73.60 ± 1.32 | 0.7701 ± 0.0375 |
| Evolved [0.5, 8.0] (Default) | 80.29 ± 1.86 | 0.8583 ± 0.0193 | 73.90 ± 2.33 | 0.7688 ± 0.0344 |
| Evolved [0.5, 16.0] | 80.52 ± 2.31 | 0.8536 ± 0.0257 | 75.40 ± 1.39 | 0.7757 ± 0.0339 |
| Evolved [1.0, 20.0] | 80.14 ± 1.42 | 0.8538 ± 0.0227 | 74.40 ± 1.98 | 0.7665 ± 0.0323 |

## Part B: Genetic Operator Hyperparameter Sensitivity (5-Fold CV)

| Configuration | WDBC Acc (%) [Leaves] | Banknote Acc (%) [Leaves] | Rotated Diag Acc (%) [Leaves] | Mean Acc (%) |
| --- | --- | --- | --- | --- |
| Tournament k_tour = 2 | 96.66 ± 0.85 [5.80] | 99.64 ± 0.46 [6.65] | 95.67 ± 0.92 [5.33] | 97.32 |
| Tournament k_tour = 3 (Default) | 96.14 ± 1.72 [5.93] | 99.56 ± 0.58 [6.69] | 95.60 ± 1.02 [5.31] | 97.10 |
| Tournament k_tour = 5 | 95.96 ± 1.80 [5.67] | 99.64 ± 0.33 [6.69] | 95.67 ± 0.92 [5.43] | 97.09 |
| Small Steps (sigma_phi=0.05, sigma_theta=0.05) | 96.31 ± 1.79 [5.89] | 99.71 ± 0.36 [6.63] | 95.80 ± 0.91 [5.62] | 97.27 |
| Default Steps (sigma_phi=0.15, sigma_theta=0.10) | 96.14 ± 1.72 [5.93] | 99.56 ± 0.58 [6.69] | 95.60 ± 1.02 [5.31] | 97.10 |
| Large Steps (sigma_phi=0.30, sigma_theta=0.20) | 96.84 ± 1.42 [6.11] | 99.64 ± 0.46 [6.81] | 95.60 ± 0.95 [5.56] | 97.36 |
| Prune Prob p_prune = 0.30 | 96.31 ± 1.02 [5.98] | 99.71 ± 0.43 [6.73] | 95.53 ± 1.00 [5.65] | 97.18 |
| Prune Prob p_prune = 0.50 (Default) | 96.14 ± 1.72 [5.93] | 99.56 ± 0.58 [6.69] | 95.60 ± 1.02 [5.31] | 97.10 |
| Prune Prob p_prune = 0.70 | 97.01 ± 1.19 [5.69] | 99.78 ± 0.29 [6.59] | 95.67 ± 0.92 [5.24] | 97.49 |

## Part C: California Housing Active Leaf Count

- California Housing (`max_nodes=25`, 150 evolved trees across 5 folds): Mean active leaves = 11.25 ± 1.85 (min = 4, max = 13)

