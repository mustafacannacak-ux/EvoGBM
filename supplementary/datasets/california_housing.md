# California Housing

- **Task:** `regression` | **Samples ($n$):** `2500` | **Features ($d$):** `8` (`8` numeric, `0` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Median district house value (100k USD); random subsample n=2,500
- **Target Summary:** mean=2.09, std=1.18, range=[0.32, 5.00]
- **Source:** Pace & Barry (1997)
- **Sampling Note:** Random subsample of 2,500 rows (seed=42) from 20,640 districts.

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MedInc` | 0 (0.00%) | 3.9105 | 1.9246 | 3.5389 | 2.5625 | 4.8094 | 2.2469 | 0.4999 | 15.0001 | 1.487 | 3.774 |
| `HouseAge` | 0 (0.00%) | 28.4352 | 12.7052 | 28.0000 | 18.0000 | 37.0000 | 19.0000 | 1.0000 | 52.0000 | 0.095 | -0.790 |
| `AveRooms` | 0 (0.00%) | 5.5964 | 4.3612 | 5.2715 | 4.4769 | 6.1372 | 1.6603 | 1.6808 | 141.9091 | 23.351 | 677.567 |
| `AveBedrms` | 0 (0.00%) | 1.1282 | 0.9287 | 1.0516 | 1.0059 | 1.1044 | 0.0985 | 0.6000 | 34.0667 | 26.555 | 836.380 |
| `Population` | 0 (0.00%) | 1448.0924 | 1267.6080 | 1170.5000 | 783.0000 | 1748.2500 | 965.2500 | 8.0000 | 28566.0000 | 6.772 | 102.610 |
| `AveOccup` | 0 (0.00%) | 2.9433 | 1.2893 | 2.8107 | 2.4233 | 3.2491 | 0.8258 | 0.9706 | 51.4000 | 22.075 | 802.245 |
| `Latitude` | 0 (0.00%) | 35.6552 | 2.1357 | 34.2800 | 33.9300 | 37.7400 | 3.8100 | 32.5500 | 41.9500 | 0.451 | -1.132 |
| `Longitude` | 0 (0.00%) | -119.5878 | 2.0215 | -118.5400 | -121.8200 | -118.0000 | 3.8200 | -124.1800 | -114.5500 | -0.302 | -1.320 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 625$ | **Spearman $\rho$:** `0.929` ($p = 8.6297e-04$) | **Top-$k$ Overlap:** `3/3`

![California Housing SHAP Summary](../figures/supp_shap_california_housing.png)
