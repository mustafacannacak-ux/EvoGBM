# Adult Census Income

- **Task:** `binary` | **Samples ($n$):** `3000` | **Features ($d$):** `14` (`6` numeric, `8` categorical)
- **Missing Values:** `337` cells (`0.8%`)
- **Target Description:** Annual income > USD 50K indicator (stratified subsample n=3,000, seed=42)
- **Target Summary:** C=2 (76.1%, 23.9%)
- **Source:** Kohavi (1996) / UCI
- **Sampling Note:** Stratified subsample of 3,000 rows from 48,842 rows.

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `age` | 0 (0.00%) | 38.6463 | 13.6966 | 37.0000 | 27.0000 | 48.0000 | 21.0000 | 17.0000 | 90.0000 | 0.522 | -0.320 |
| `fnlwgt` | 0 (0.00%) | 189369.8180 | 100762.5544 | 180207.5000 | 117788.0000 | 237455.5000 | 119667.5000 | 13769.0000 | 910398.0000 | 1.073 | 2.629 |
| `education-num` | 0 (0.00%) | 10.0833 | 2.5769 | 10.0000 | 9.0000 | 13.0000 | 4.0000 | 1.0000 | 16.0000 | -0.347 | 0.639 |
| `capital-gain` | 0 (0.00%) | 903.7957 | 6253.7896 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 99999.0000 | 13.624 | 208.713 |
| `capital-loss` | 0 (0.00%) | 85.5663 | 402.6312 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3900.0000 | 4.702 | 21.533 |
| `hours-per-week` | 0 (0.00%) | 40.5240 | 12.8815 | 40.0000 | 40.0000 | 45.0000 | 5.0000 | 1.0000 | 99.0000 | 0.345 | 2.829 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `workclass` | 137 (4.57%) | 6 | `Private` | 72.76% | 1.455 |
| `education` | 0 (0.00%) | 16 | `HS-grad` | 33.77% | 2.895 |
| `marital-status` | 0 (0.00%) | 7 | `Married-civ-spouse` | 46.33% | 1.830 |
| `occupation` | 137 (4.57%) | 14 | `Prof-specialty` | 13.76% | 3.407 |
| `relationship` | 0 (0.00%) | 6 | `Husband` | 41.40% | 2.150 |
| `race` | 0 (0.00%) | 5 | `White` | 85.73% | 0.784 |
| `sex` | 0 (0.00%) | 2 | `Male` | 68.20% | 0.902 |
| `native-country` | 63 (2.10%) | 39 | `United-States` | 90.47% | 0.881 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 750$ | **Spearman $\rho$:** `0.833` ($p = 2.1655e-04$) | **Top-$k$ Overlap:** `1/3`

![Adult Census Income SHAP Summary](../figures/supp_shap_adult.png)
