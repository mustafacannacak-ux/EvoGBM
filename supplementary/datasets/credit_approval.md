# Credit Approval (CRX)

- **Task:** `binary` | **Samples ($n$):** `690` | **Features ($d$):** `15` (`6` numeric, `9` categorical)
- **Missing Values:** `67` cells (`0.65%`)
- **Target Description:** Credit card application approval (0 = rejected, 1 = approved)
- **Target Summary:** C=2 (55.5%, 44.5%)
- **Source:** Quinlan (1987) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A2` | 12 (1.74%) | 31.5682 | 11.9579 | 28.4600 | 22.6025 | 38.2300 | 15.6275 | 13.7500 | 80.2500 | 1.146 | 1.119 |
| `A3` | 0 (0.00%) | 4.7587 | 4.9782 | 2.7500 | 1.0000 | 7.2075 | 6.2075 | 0.0000 | 28.0000 | 1.489 | 2.274 |
| `A8` | 0 (0.00%) | 2.2234 | 3.3465 | 1.0000 | 0.1650 | 2.6250 | 2.4600 | 0.0000 | 28.5000 | 2.891 | 11.200 |
| `A11` | 0 (0.00%) | 2.4000 | 4.8629 | 0.0000 | 0.0000 | 3.0000 | 3.0000 | 0.0000 | 67.0000 | 5.153 | 50.829 |
| `A14` | 13 (1.88%) | 184.0148 | 173.8068 | 160.0000 | 75.0000 | 276.0000 | 201.0000 | 0.0000 | 2000.0000 | 2.724 | 19.497 |
| `A15` | 0 (0.00%) | 1017.3855 | 5210.1026 | 5.0000 | 0.0000 | 395.5000 | 395.5000 | 0.0000 | 100000.0000 | 13.141 | 214.670 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `A1` | 12 (1.74%) | 2 | `b` | 69.03% | 0.893 |
| `A4` | 6 (0.87%) | 3 | `u` | 75.88% | 0.820 |
| `A5` | 6 (0.87%) | 3 | `g` | 75.88% | 0.820 |
| `A6` | 9 (1.30%) | 14 | `c` | 20.12% | 3.513 |
| `A7` | 9 (1.30%) | 9 | `v` | 58.59% | 1.803 |
| `A9` | 0 (0.00%) | 2 | `t` | 52.32% | 0.998 |
| `A10` | 0 (0.00%) | 2 | `f` | 57.25% | 0.985 |
| `A12` | 0 (0.00%) | 2 | `f` | 54.20% | 0.995 |
| `A13` | 0 (0.00%) | 3 | `g` | 90.58% | 0.501 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 173$ | **Spearman $\rho$:** `0.893` ($p = 7.4947e-06$) | **Top-$k$ Overlap:** `2/3`

![Credit Approval (CRX) SHAP Summary](../figures/supp_shap_credit_approval.png)
