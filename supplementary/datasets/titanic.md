# Titanic Survival

- **Task:** `binary` | **Samples ($n$):** `1309` | **Features ($d$):** `7` (`5` numeric, `2` categorical)
- **Missing Values:** `266` cells (`2.9%`)
- **Target Description:** Binary survival indicator (0 = perished, 1 = survived)
- **Target Summary:** C=2 (61.8%, 38.2%)
- **Source:** Dawson (1995) / OpenML

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pclass` | 0 (0.00%) | 2.2949 | 0.8378 | 3.0000 | 2.0000 | 3.0000 | 1.0000 | 1.0000 | 3.0000 | -0.599 | -1.315 |
| `age` | 263 (20.09%) | 29.8811 | 14.4135 | 28.0000 | 21.0000 | 39.0000 | 18.0000 | 0.1667 | 80.0000 | 0.408 | 0.147 |
| `sibsp` | 0 (0.00%) | 0.4989 | 1.0417 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 8.0000 | 3.844 | 20.043 |
| `parch` | 0 (0.00%) | 0.3850 | 0.8656 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9.0000 | 3.669 | 21.541 |
| `fare` | 1 (0.08%) | 33.2955 | 51.7587 | 14.4542 | 7.8958 | 31.2750 | 23.3792 | 0.0000 | 512.3292 | 4.368 | 27.028 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `sex` | 0 (0.00%) | 2 | `male` | 64.40% | 0.939 |
| `embarked` | 2 (0.15%) | 3 | `S` | 69.93% | 1.152 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 328$ | **Spearman $\rho$:** `0.821` ($p = 2.3449e-02$) | **Top-$k$ Overlap:** `3/3`

![Titanic Survival SHAP Summary](../figures/supp_shap_titanic.png)
