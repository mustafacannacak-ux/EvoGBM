# Abalone Age Prediction

- **Task:** `regression` | **Samples ($n$):** `4177` | **Features ($d$):** `8` (`7` numeric, `1` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Number of shell rings (age proxy = rings + 1.5 years)
- **Target Summary:** mean=9.93, std=3.22, range=[1.00, 29.00]
- **Source:** Nash et al. (1994) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Length` | 0 (0.00%) | 0.5240 | 0.1201 | 0.5450 | 0.4500 | 0.6150 | 0.1650 | 0.0750 | 0.8150 | -0.640 | 0.065 |
| `Diameter` | 0 (0.00%) | 0.4079 | 0.0992 | 0.4250 | 0.3500 | 0.4800 | 0.1300 | 0.0550 | 0.6500 | -0.609 | -0.045 |
| `Height` | 0 (0.00%) | 0.1395 | 0.0418 | 0.1400 | 0.1150 | 0.1650 | 0.0500 | 0.0000 | 1.1300 | 3.129 | 76.026 |
| `Whole_weight` | 0 (0.00%) | 0.8287 | 0.4904 | 0.7995 | 0.4415 | 1.1530 | 0.7115 | 0.0020 | 2.8255 | 0.531 | -0.024 |
| `Shucked_weight` | 0 (0.00%) | 0.3594 | 0.2220 | 0.3360 | 0.1860 | 0.5020 | 0.3160 | 0.0010 | 1.4880 | 0.719 | 0.595 |
| `Viscera_weight` | 0 (0.00%) | 0.1806 | 0.1096 | 0.1710 | 0.0935 | 0.2530 | 0.1595 | 0.0005 | 0.7600 | 0.592 | 0.084 |
| `Shell_weight` | 0 (0.00%) | 0.2388 | 0.1392 | 0.2340 | 0.1300 | 0.3290 | 0.1990 | 0.0015 | 1.0050 | 0.621 | 0.532 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `Sex` | 0 (0.00%) | 3 | `M` | 36.58% | 1.582 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 1045$ | **Spearman $\rho$:** `0.929` ($p = 8.6297e-04$) | **Top-$k$ Overlap:** `3/3`

![Abalone Age Prediction SHAP Summary](../figures/supp_shap_abalone.png)
