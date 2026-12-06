# Banknote Authentication

- **Task:** `binary` | **Samples ($n$):** `1372` | **Features ($d$):** `4` (`4` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Banknote authenticity (0 = genuine, 1 = forged)
- **Target Summary:** C=2 (55.5%, 44.5%)
- **Source:** Lohweg (2012) / OpenML

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1` | 0 (0.00%) | 0.4337 | 2.8428 | 0.4962 | -1.7730 | 2.8215 | 4.5945 | -7.0421 | 6.8248 | -0.149 | -0.752 |
| `V2` | 0 (0.00%) | 1.9224 | 5.8690 | 2.3197 | -1.7082 | 6.8146 | 8.5228 | -13.7731 | 12.9516 | -0.394 | -0.437 |
| `V3` | 0 (0.00%) | 1.3976 | 4.3100 | 0.6166 | -1.5750 | 3.1792 | 4.7542 | -5.2861 | 17.9274 | 1.089 | 1.270 |
| `V4` | 0 (0.00%) | -1.1917 | 2.1010 | -0.5867 | -2.4134 | 0.3948 | 2.8083 | -8.5482 | 2.4495 | -1.022 | 0.497 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 343$ | **Spearman $\rho$:** `1.000` ($p = <1e-15$) | **Top-$k$ Overlap:** `3/3`

![Banknote Authentication SHAP Summary](../figures/supp_shap_banknote.png)
