# Auto MPG Fuel Consumption

- **Task:** `regression` | **Samples ($n$):** `398` | **Features ($d$):** `7` (`4` numeric, `3` categorical)
- **Missing Values:** `6` cells (`0.22%`)
- **Target Description:** City-cycle fuel consumption (miles per gallon)
- **Target Summary:** mean=23.51, std=7.81, range=[9.00, 46.60]
- **Source:** Quinlan (1993) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `displacement` | 0 (0.00%) | 193.4259 | 104.2698 | 148.5000 | 104.2500 | 262.0000 | 157.7500 | 68.0000 | 455.0000 | 0.720 | -0.747 |
| `horsepower` | 6 (1.51%) | 104.4694 | 38.4912 | 93.5000 | 75.0000 | 126.0000 | 51.0000 | 46.0000 | 230.0000 | 1.087 | 0.697 |
| `weight` | 0 (0.00%) | 2970.4246 | 846.8418 | 2803.5000 | 2223.7500 | 3608.0000 | 1384.2500 | 1613.0000 | 5140.0000 | 0.531 | -0.786 |
| `acceleration` | 0 (0.00%) | 15.5681 | 2.7577 | 15.5000 | 13.8250 | 17.1750 | 3.3500 | 8.0000 | 24.8000 | 0.279 | 0.419 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `cylinders` | 0 (0.00%) | 5 | `4` | 51.26% | 1.592 |
| `model` | 0 (0.00%) | 13 | `73` | 10.05% | 3.691 |
| `origin` | 0 (0.00%) | 3 | `1` | 62.56% | 1.327 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 100$ | **Spearman $\rho$:** `0.893` ($p = 6.8072e-03$) | **Top-$k$ Overlap:** `2/3`

![Auto MPG Fuel Consumption SHAP Summary](../figures/supp_shap_auto_mpg.png)
