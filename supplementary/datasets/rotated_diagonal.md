# Rotated Diagonal (x1 + 1.5x2 > 0)

- **Task:** `ablation` | **Samples ($n$):** `1500` | **Features ($d$):** `2` (`2` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Tilted linear boundary (x1 + 1.5*x2 > 0) with 4% label noise
- **Target Summary:** C=2 (50.0%, 50.0%)
- **Source:** Synthetic

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `x1` | 0 (0.00%) | -0.0356 | 0.9997 | -0.0215 | -0.7122 | 0.6191 | 1.3313 | -2.9645 | 3.1789 | 0.028 | -0.096 |
| `x2` | 0 (0.00%) | -0.0155 | 1.0158 | 0.0167 | -0.6888 | 0.6381 | 1.3269 | -3.6484 | 3.0595 | -0.097 | 0.087 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 375$ | **Spearman $\rho$:** `1.000` ($p = --$) | **Top-$k$ Overlap:** `2/2`

![Rotated Diagonal (x1 + 1.5x2 > 0) SHAP Summary](../figures/supp_shap_rotated_diagonal.png)
