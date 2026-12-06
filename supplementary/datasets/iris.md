# Iris

- **Task:** `multiclass` | **Samples ($n$):** `150` | **Features ($d$):** `4` (`4` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** 3 Iris botanical species (Setosa, Versicolor, Virginica)
- **Target Summary:** C=3 (33.3%, 33.3%, 33.3%)
- **Source:** Fisher (1936) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sepal length (cm)` | 0 (0.00%) | 5.8433 | 0.8281 | 5.8000 | 5.1000 | 6.4000 | 1.3000 | 4.3000 | 7.9000 | 0.315 | -0.552 |
| `sepal width (cm)` | 0 (0.00%) | 3.0573 | 0.4359 | 3.0000 | 2.8000 | 3.3000 | 0.5000 | 2.0000 | 4.4000 | 0.319 | 0.228 |
| `petal length (cm)` | 0 (0.00%) | 3.7580 | 1.7653 | 4.3500 | 1.6000 | 5.1000 | 3.5000 | 1.0000 | 6.9000 | -0.275 | -1.402 |
| `petal width (cm)` | 0 (0.00%) | 1.1993 | 0.7622 | 1.3000 | 0.3000 | 1.8000 | 1.5000 | 0.1000 | 2.5000 | -0.103 | -1.341 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 38$ | **Spearman $\rho$:** `1.000` ($p = <1e-15$) | **Top-$k$ Overlap:** `3/3`

![Iris SHAP Summary](../figures/supp_shap_iris.png)
