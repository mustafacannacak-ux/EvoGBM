# Bank Marketing (Direct)

- **Task:** `binary` | **Samples ($n$):** `3000` | **Features ($d$):** `16` (`7` numeric, `9` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Term deposit subscription (stratified subsample n=3,000, ~11.7% positive)
- **Target Summary:** C=2 (88.3%, 11.7%)
- **Source:** Moro et al. (2014) / UCI
- **Sampling Note:** Stratified subsample of 3,000 rows from 45,211 rows.

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1` | 0 (0.00%) | 40.6480 | 10.8055 | 38.0000 | 32.0000 | 48.0000 | 16.0000 | 18.0000 | 90.0000 | 0.817 | 0.680 |
| `V6` | 0 (0.00%) | 1320.3793 | 2710.3648 | 422.0000 | 69.0000 | 1374.2500 | 1305.2500 | -2082.0000 | 34646.0000 | 4.952 | 35.919 |
| `V10` | 0 (0.00%) | 15.7073 | 8.3286 | 16.0000 | 8.0000 | 21.0000 | 13.0000 | 1.0000 | 31.0000 | 0.140 | -1.082 |
| `V12` | 0 (0.00%) | 259.0723 | 266.7907 | 176.0000 | 101.0000 | 315.0000 | 214.0000 | 5.0000 | 3881.0000 | 3.592 | 25.361 |
| `V13` | 0 (0.00%) | 2.7613 | 3.1332 | 2.0000 | 1.0000 | 3.0000 | 2.0000 | 1.0000 | 63.0000 | 5.728 | 63.668 |
| `V14` | 0 (0.00%) | 38.9687 | 100.2079 | -1.0000 | -1.0000 | -1.0000 | 0.0000 | -1.0000 | 842.0000 | 2.671 | 7.178 |
| `V15` | 0 (0.00%) | 0.5907 | 2.4634 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 58.0000 | 11.699 | 203.997 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `V2` | 0 (0.00%) | 12 | `blue-collar` | 22.03% | 3.069 |
| `V3` | 0 (0.00%) | 3 | `married` | 59.90% | 1.315 |
| `V4` | 0 (0.00%) | 4 | `secondary` | 52.57% | 1.605 |
| `V5` | 0 (0.00%) | 2 | `no` | 98.20% | 0.130 |
| `V7` | 0 (0.00%) | 2 | `yes` | 55.00% | 0.993 |
| `V8` | 0 (0.00%) | 2 | `no` | 83.83% | 0.638 |
| `V9` | 0 (0.00%) | 3 | `cellular` | 63.13% | 1.212 |
| `V11` | 0 (0.00%) | 12 | `may` | 29.77% | 2.955 |
| `V16` | 0 (0.00%) | 4 | `unknown` | 82.90% | 0.898 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 750$ | **Spearman $\rho$:** `0.803` ($p = 1.8052e-04$) | **Top-$k$ Overlap:** `2/3`

![Bank Marketing (Direct) SHAP Summary](../figures/supp_shap_bank_marketing.png)
