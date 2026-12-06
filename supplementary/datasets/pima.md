# Pima Indians Diabetes

- **Task:** `binary` | **Samples ($n$):** `768` | **Features ($d$):** `8` (`8` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Diabetes onset within 5 years (0 = negative, 1 = positive)
- **Target Summary:** C=2 (65.1%, 34.9%)
- **Source:** Smith et al. (1988) / OpenML

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `preg` | 0 (0.00%) | 3.8451 | 3.3696 | 3.0000 | 1.0000 | 6.0000 | 5.0000 | 0.0000 | 17.0000 | 0.902 | 0.159 |
| `plas` | 0 (0.00%) | 120.8945 | 31.9726 | 117.0000 | 99.0000 | 140.2500 | 41.2500 | 0.0000 | 199.0000 | 0.174 | 0.641 |
| `pres` | 0 (0.00%) | 69.1055 | 19.3558 | 72.0000 | 62.0000 | 80.0000 | 18.0000 | 0.0000 | 122.0000 | -1.844 | 5.180 |
| `skin` | 0 (0.00%) | 20.5365 | 15.9522 | 23.0000 | 0.0000 | 32.0000 | 32.0000 | 0.0000 | 99.0000 | 0.109 | -0.520 |
| `insu` | 0 (0.00%) | 79.7995 | 115.2440 | 30.5000 | 0.0000 | 127.2500 | 127.2500 | 0.0000 | 846.0000 | 2.272 | 7.214 |
| `mass` | 0 (0.00%) | 31.9926 | 7.8842 | 32.0000 | 27.3000 | 36.6000 | 9.3000 | 0.0000 | 67.1000 | -0.429 | 3.290 |
| `pedi` | 0 (0.00%) | 0.4719 | 0.3313 | 0.3725 | 0.2438 | 0.6262 | 0.3825 | 0.0780 | 2.4200 | 1.920 | 5.595 |
| `age` | 0 (0.00%) | 33.2409 | 11.7602 | 29.0000 | 24.0000 | 41.0000 | 17.0000 | 21.0000 | 81.0000 | 1.130 | 0.643 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 192$ | **Spearman $\rho$:** `0.952` ($p = 2.6040e-04$) | **Top-$k$ Overlap:** `2/3`

![Pima Indians Diabetes SHAP Summary](../figures/supp_shap_pima.png)
