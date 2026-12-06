# Airfoil Self-Noise

- **Task:** `regression` | **Samples ($n$):** `1503` | **Features ($d$):** `5` (`5` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Scaled sound pressure level (dB)
- **Target Summary:** mean=124.84, std=6.90, range=[103.38, 140.99]
- **Source:** Brooks et al. (1989) / NASA-UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frequency` | 0 (0.00%) | 2886.3806 | 3152.5731 | 1600.0000 | 800.0000 | 4000.0000 | 3200.0000 | 200.0000 | 20000.0000 | 2.137 | 5.709 |
| `angle_of_attack` | 0 (0.00%) | 6.7823 | 5.9181 | 5.4000 | 2.0000 | 9.9000 | 7.9000 | 0.0000 | 22.2000 | 0.689 | -0.413 |
| `chord_length` | 0 (0.00%) | 0.1365 | 0.0935 | 0.1016 | 0.0508 | 0.2286 | 0.1778 | 0.0254 | 0.3048 | 0.457 | -1.038 |
| `free_stream_velocity` | 0 (0.00%) | 50.8607 | 15.5728 | 39.6000 | 39.6000 | 71.3000 | 31.7000 | 31.7000 | 71.3000 | 0.236 | -1.564 |
| `displacement_thickness` | 0 (0.00%) | 0.0111 | 0.0132 | 0.0050 | 0.0025 | 0.0156 | 0.0130 | 0.0004 | 0.0584 | 1.702 | 2.219 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 376$ | **Spearman $\rho$:** `1.000` ($p = <1e-15$) | **Top-$k$ Overlap:** `3/3`

![Airfoil Self-Noise SHAP Summary](../figures/supp_shap_airfoil.png)
