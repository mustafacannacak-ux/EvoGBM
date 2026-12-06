# Energy Efficiency (Heating Load)

- **Task:** `regression` | **Samples ($n$):** `768` | **Features ($d$):** `8` (`8` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Residential building heating load (kWh/m^2)
- **Target Summary:** mean=22.31, std=10.08, range=[6.01, 43.10]
- **Source:** Tsanas & Xifara (2012) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `relative_compactness` | 0 (0.00%) | 0.7642 | 0.1058 | 0.7500 | 0.6825 | 0.8300 | 0.1475 | 0.6200 | 0.9800 | 0.496 | -0.707 |
| `surface_area` | 0 (0.00%) | 671.7083 | 88.0861 | 673.7500 | 606.3750 | 741.1250 | 134.7500 | 514.5000 | 808.5000 | -0.125 | -1.059 |
| `wall_area` | 0 (0.00%) | 318.5000 | 43.6265 | 318.5000 | 294.0000 | 343.0000 | 49.0000 | 245.0000 | 416.5000 | 0.533 | 0.117 |
| `roof_area` | 0 (0.00%) | 176.6042 | 45.1660 | 183.7500 | 140.8750 | 220.5000 | 79.6250 | 110.2500 | 220.5000 | -0.163 | -1.777 |
| `overall_height` | 0 (0.00%) | 5.2500 | 1.7511 | 5.2500 | 3.5000 | 7.0000 | 3.5000 | 3.5000 | 7.0000 | 0.000 | -2.005 |
| `orientation` | 0 (0.00%) | 3.5000 | 1.1188 | 3.5000 | 2.7500 | 4.2500 | 1.5000 | 2.0000 | 5.0000 | 0.000 | -1.361 |
| `glazing_area` | 0 (0.00%) | 0.2344 | 0.1332 | 0.2500 | 0.1000 | 0.4000 | 0.3000 | 0.0000 | 0.4000 | -0.060 | -1.328 |
| `glazing_area_distribution` | 0 (0.00%) | 2.8125 | 1.5510 | 3.0000 | 1.7500 | 4.0000 | 2.2500 | 0.0000 | 5.0000 | -0.089 | -1.149 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 192$ | **Spearman $\rho$:** `0.357` ($p = 3.8512e-01$) | **Top-$k$ Overlap:** `1/3`

![Energy Efficiency (Heating Load) SHAP Summary](../figures/supp_shap_energy_heat.png)
