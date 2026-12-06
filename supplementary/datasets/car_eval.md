# Car Evaluation

- **Task:** `multiclass` | **Samples ($n$):** `1728` | **Features ($d$):** `6` (`0` numeric, `6` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** 4 acceptability classes (unacc, acc, good, vgood); 100% categorical
- **Target Summary:** C=4 (22.2%, 4.0%, 70.0%, 3.8%)
- **Source:** Bohanec & Rajkovic (1988) / UCI

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `buying` | 0 (0.00%) | 4 | `vhigh` | 25.00% | 2.000 |
| `maint` | 0 (0.00%) | 4 | `vhigh` | 25.00% | 2.000 |
| `doors` | 0 (0.00%) | 4 | `2` | 25.00% | 2.000 |
| `persons` | 0 (0.00%) | 3 | `2` | 33.33% | 1.585 |
| `lug_boot` | 0 (0.00%) | 3 | `small` | 33.33% | 1.585 |
| `safety` | 0 (0.00%) | 3 | `low` | 33.33% | 1.585 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 432$ | **Spearman $\rho$:** `1.000` ($p = <1e-15$) | **Top-$k$ Overlap:** `3/3`

![Car Evaluation SHAP Summary](../figures/supp_shap_car_eval.png)
