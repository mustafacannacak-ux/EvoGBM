# Blood Transfusion Service

- **Task:** `binary` | **Samples ($n$):** `748` | **Features ($d$):** `4` (`4` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Blood donation in March 2007 (0 = no, 1 = yes)
- **Target Summary:** C=2 (76.2%, 23.8%)
- **Source:** Yeh et al. (2009) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1` | 0 (0.00%) | 9.5067 | 8.0954 | 7.0000 | 2.7500 | 14.0000 | 11.2500 | 0.0000 | 74.0000 | 1.880 | 9.391 |
| `V2` | 0 (0.00%) | 5.5147 | 5.8393 | 4.0000 | 2.0000 | 7.0000 | 5.0000 | 1.0000 | 50.0000 | 3.211 | 15.876 |
| `V3` | 0 (0.00%) | 1378.6765 | 1459.8268 | 1000.0000 | 500.0000 | 1750.0000 | 1250.0000 | 250.0000 | 12500.0000 | 3.211 | 15.876 |
| `V4` | 0 (0.00%) | 34.2821 | 24.3767 | 28.0000 | 16.0000 | 50.0000 | 34.0000 | 2.0000 | 98.0000 | 0.749 | -0.246 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 187$ | **Spearman $\rho$:** `0.800` ($p = 2.0000e-01$) | **Top-$k$ Overlap:** `3/3`

![Blood Transfusion Service SHAP Summary](../figures/supp_shap_blood_transfusion.png)
