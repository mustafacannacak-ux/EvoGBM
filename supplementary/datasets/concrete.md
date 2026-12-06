# Concrete Compressive Strength

- **Task:** `regression` | **Samples ($n$):** `1030` | **Features ($d$):** `8` (`8` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Concrete compressive strength (MPa)
- **Target Summary:** mean=35.82, std=16.70, range=[2.33, 82.60]
- **Source:** Yeh (1998) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cement` | 0 (0.00%) | 281.1656 | 104.5071 | 272.9000 | 192.3750 | 350.0000 | 157.6250 | 102.0000 | 540.0000 | 0.510 | -0.521 |
| `blast_furnace_slag` | 0 (0.00%) | 73.8955 | 86.2791 | 22.0000 | 0.0000 | 142.9500 | 142.9500 | 0.0000 | 359.4000 | 0.801 | -0.508 |
| `fly_ash` | 0 (0.00%) | 54.1871 | 63.9965 | 0.0000 | 0.0000 | 118.2700 | 118.2700 | 0.0000 | 200.1000 | 0.537 | -1.329 |
| `water` | 0 (0.00%) | 181.5664 | 21.3556 | 185.0000 | 164.9000 | 192.0000 | 27.1000 | 121.7500 | 247.0000 | 0.074 | 0.123 |
| `superplasticizer` | 0 (0.00%) | 6.2031 | 5.9735 | 6.3500 | 0.0000 | 10.1600 | 10.1600 | 0.0000 | 32.2000 | 0.908 | 1.413 |
| `coarse_aggregate` | 0 (0.00%) | 972.9186 | 77.7538 | 968.0000 | 932.0000 | 1029.4000 | 97.4000 | 801.0000 | 1145.0000 | -0.040 | -0.599 |
| `fine_aggregate` | 0 (0.00%) | 773.5789 | 80.1754 | 779.5100 | 730.9500 | 824.0000 | 93.0500 | 594.0000 | 992.6000 | -0.253 | -0.102 |
| `age` | 0 (0.00%) | 45.6621 | 63.1699 | 28.0000 | 7.0000 | 56.0000 | 49.0000 | 1.0000 | 365.0000 | 3.269 | 12.169 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 258$ | **Spearman $\rho$:** `0.952` ($p = 2.6040e-04$) | **Top-$k$ Overlap:** `3/3`

![Concrete Compressive Strength SHAP Summary](../figures/supp_shap_concrete.png)
