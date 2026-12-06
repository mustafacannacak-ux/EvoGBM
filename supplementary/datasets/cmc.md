# Contraceptive Method Choice

- **Task:** `multiclass` | **Samples ($n$):** `1473` | **Features ($d$):** `9` (`2` numeric, `7` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** 3 contraceptive method choices (none, long-term, short-term)
- **Target Summary:** C=3 (42.7%, 22.6%, 34.7%)
- **Source:** Lim et al. (2000) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Wifes_age` | 0 (0.00%) | 32.5384 | 8.2272 | 32.0000 | 26.0000 | 39.0000 | 13.0000 | 16.0000 | 49.0000 | 0.256 | -0.944 |
| `Number_of_children_ever_born` | 0 (0.00%) | 3.2614 | 2.3585 | 3.0000 | 1.0000 | 4.0000 | 3.0000 | 0.0000 | 16.0000 | 1.099 | 1.530 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `Wifes_education` | 0 (0.00%) | 4 | `4` | 39.17% | 1.867 |
| `Husbands_education` | 0 (0.00%) | 4 | `4` | 61.03% | 1.448 |
| `Wifes_religion` | 0 (0.00%) | 2 | `1` | 85.06% | 0.608 |
| `Wifes_now_working%3F` | 0 (0.00%) | 2 | `1` | 74.95% | 0.812 |
| `Husbands_occupation` | 0 (0.00%) | 4 | `3` | 39.71% | 1.672 |
| `Standard-of-living_index` | 0 (0.00%) | 4 | `4` | 46.44% | 1.758 |
| `Media_exposure` | 0 (0.00%) | 2 | `0` | 92.60% | 0.381 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 369$ | **Spearman $\rho$:** `0.850` ($p = 3.7048e-03$) | **Top-$k$ Overlap:** `3/3`

![Contraceptive Method Choice SHAP Summary](../figures/supp_shap_cmc.png)
