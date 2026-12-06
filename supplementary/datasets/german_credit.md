# German Credit Risk

- **Task:** `binary` | **Samples ($n$):** `1000` | **Features ($d$):** `20` (`7` numeric, `13` categorical)
- **Missing Values:** `0` cells (`0.0%`)
- **Target Description:** Creditworthiness classification (0 = bad, 1 = good)
- **Target Summary:** C=2 (30.0%, 70.0%)
- **Source:** Hofmann (1994) / UCI

## Numeric Feature Descriptive Statistics

| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `duration` | 0 (0.00%) | 20.9030 | 12.0588 | 18.0000 | 12.0000 | 24.0000 | 12.0000 | 4.0000 | 72.0000 | 1.094 | 0.920 |
| `credit_amount` | 0 (0.00%) | 3271.2580 | 2822.7369 | 2319.5000 | 1365.5000 | 3972.2500 | 2606.7500 | 250.0000 | 18424.0000 | 1.950 | 4.293 |
| `installment_commitment` | 0 (0.00%) | 2.9730 | 1.1187 | 3.0000 | 2.0000 | 4.0000 | 2.0000 | 1.0000 | 4.0000 | -0.531 | -1.210 |
| `residence_since` | 0 (0.00%) | 2.8450 | 1.1037 | 3.0000 | 2.0000 | 4.0000 | 2.0000 | 1.0000 | 4.0000 | -0.273 | -1.381 |
| `age` | 0 (0.00%) | 35.5460 | 11.3755 | 33.0000 | 27.0000 | 42.0000 | 15.0000 | 19.0000 | 75.0000 | 1.021 | 0.596 |
| `existing_credits` | 0 (0.00%) | 1.4070 | 0.5777 | 1.0000 | 1.0000 | 2.0000 | 1.0000 | 1.0000 | 4.0000 | 1.273 | 1.604 |
| `num_dependents` | 0 (0.00%) | 1.1550 | 0.3621 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 2.0000 | 1.909 | 1.649 |

## Categorical Feature Descriptive Statistics

| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |
| --- | ---: | ---: | --- | ---: | ---: |
| `checking_status` | 0 (0.00%) | 4 | `no checking` | 39.40% | 1.802 |
| `credit_history` | 0 (0.00%) | 5 | `existing paid` | 53.00% | 1.712 |
| `purpose` | 0 (0.00%) | 10 | `radio/tv` | 28.00% | 2.667 |
| `savings_status` | 0 (0.00%) | 5 | `<100` | 60.30% | 1.688 |
| `employment` | 0 (0.00%) | 5 | `1<=X<4` | 33.90% | 2.155 |
| `personal_status` | 0 (0.00%) | 4 | `male single` | 54.80% | 1.532 |
| `other_parties` | 0 (0.00%) | 3 | `none` | 90.70% | 0.538 |
| `property_magnitude` | 0 (0.00%) | 4 | `car` | 33.20% | 1.948 |
| `other_payment_plans` | 0 (0.00%) | 3 | `none` | 81.40% | 0.845 |
| `housing` | 0 (0.00%) | 3 | `own` | 71.30% | 1.139 |
| `job` | 0 (0.00%) | 4 | `skilled` | 63.00% | 1.413 |
| `own_telephone` | 0 (0.00%) | 2 | `none` | 59.60% | 0.973 |
| `foreign_worker` | 0 (0.00%) | 2 | `yes` | 96.30% | 0.228 |

## SHAP vs. GenBoost Oblique Structural Gain ($\mathcal{I}_f$)

- **Held-out Test Split ($25\%$):** $n_{\text{test}} = 250$ | **Spearman $\rho$:** `0.630` ($p = 2.9050e-03$) | **Top-$k$ Overlap:** `2/3`

![German Credit Risk SHAP Summary](../figures/supp_shap_german_credit.png)
