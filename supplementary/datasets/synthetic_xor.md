# Synthetic Non-Linear XOR

- **Task:** `binary` | **Samples ($n$):** `1200` | **Features ($d$):** `2` (`2` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Quadrant XOR indicator (x1 * x2 > 0) with 8% label noise
- **Target Summary:** C=2 (49.2%, 50.8%)
- **Source:** Synthetic

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `x1` | 0 (0.00%) | -0.0056 | 1.4681 | -0.0892 | -1.2797 | 1.3074 | 2.5872 | -2.4972 | 2.4988 | 0.033 | -1.251 |
| `x2` | 0 (0.00%) | -0.0154 | 1.4440 | -0.0437 | -1.2953 | 1.2634 | 2.5588 | -2.4974 | 2.4955 | 0.032 | -1.193 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 300$ | **Spearman $\rho$:** `1.000` ($p = --$) | **Top-$k$ Overlap:** `2/2`

![Synthetic Non-Linear XOR SHAP Summary](../figures/supp_shap_synthetic_xor.png)
