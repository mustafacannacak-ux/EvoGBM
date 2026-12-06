# GenBoost Supplementary Material (30-Dataset Benchmark Suite)

Complete descriptive statistics (mean, standard deviation, median, quartiles, IQR, min/max, Fisher-Pearson skewness, excess kurtosis, categorical cardinality/mode/entropy, missingness) across all **30 benchmark datasets** and all features, together with per-dataset Monte Carlo Permutation SHAP vs. Native Oblique Structural Gain ($\mathcal{I}_f$) explainability comparisons.

## Downloadable Machine-Readable Tables

- [`dataset_summary.csv`](dataset_summary.csv) — Dataset-level metadata for all 30 tasks.
- [`feature_statistics.csv`](feature_statistics.csv) — Exact feature-level descriptive statistics across every numeric and categorical attribute.
- [`shap_summary_30.csv`](shap_summary_30.csv) — SHAP vs. $\mathcal{I}_f$ Spearman rank correlations across all 30 datasets.
- [`runtime_breakdown_30.csv`](runtime_breakdown_30.csv) — Per-dataset single-fold and 5-fold total training wall-clock runtimes (`s`) for CART, XGBoost, LightGBM, CatBoost, and GenBoost under fixed-budget and Nested 5-Fold HPO protocols.

## Dataset Catalog & Individual Feature Pages

| # | Dataset | Task | Samples ($n$) | Features ($d$) | Cat. | Missing (%) | Spearman $\rho$ | Feature & SHAP Page |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | Titanic Survival | `binary` | 1309 | 7 | 2 | 2.90% | 0.821 | [titanic.md](datasets/titanic.md) |
| 2 | German Credit Risk | `binary` | 1000 | 20 | 13 | 0.00% | 0.630 | [german_credit.md](datasets/german_credit.md) |
| 3 | Breast Cancer (WDBC) | `binary` | 569 | 30 | 0 | 0.00% | 0.931 | [wdbc.md](datasets/wdbc.md) |
| 4 | Banknote Authentication | `binary` | 1372 | 4 | 0 | 0.00% | 1.000 | [banknote.md](datasets/banknote.md) |
| 5 | Ionosphere Radar | `binary` | 351 | 34 | 0 | 0.00% | 0.880 | [ionosphere.md](datasets/ionosphere.md) |
| 6 | Pima Indians Diabetes | `binary` | 768 | 8 | 0 | 0.00% | 0.952 | [pima.md](datasets/pima.md) |
| 7 | Synthetic Non-Linear XOR | `binary` | 1200 | 2 | 0 | 0.00% | 1.000 | [synthetic_xor.md](datasets/synthetic_xor.md) |
| 8 | Credit Approval (CRX) | `binary` | 690 | 15 | 9 | 0.65% | 0.893 | [credit_approval.md](datasets/credit_approval.md) |
| 9 | Adult Census Income | `binary` | 3000 | 14 | 8 | 0.80% | 0.833 | [adult.md](datasets/adult.md) |
| 10 | Heart Disease (Statlog) | `binary` | 270 | 13 | 0 | 0.00% | 0.989 | [heart_statlog.md](datasets/heart_statlog.md) |
| 11 | Sonar (Mines vs. Rocks) | `binary` | 208 | 60 | 0 | 0.00% | 0.926 | [sonar.md](datasets/sonar.md) |
| 12 | Spambase Email Classification | `binary` | 4601 | 57 | 0 | 0.00% | 0.868 | [spambase.md](datasets/spambase.md) |
| 13 | QSAR Biodegradation | `binary` | 1055 | 41 | 0 | 0.00% | 0.849 | [qsar_biodeg.md](datasets/qsar_biodeg.md) |
| 14 | Blood Transfusion Service | `binary` | 748 | 4 | 0 | 0.00% | 0.800 | [blood_transfusion.md](datasets/blood_transfusion.md) |
| 15 | Bank Marketing (Direct) | `binary` | 3000 | 16 | 9 | 0.00% | 0.803 | [bank_marketing.md](datasets/bank_marketing.md) |
| 16 | Rotated Diagonal (x1 + 1.5x2 > 0) | `ablation` | 1500 | 2 | 0 | 0.00% | 1.000 | [rotated_diagonal.md](datasets/rotated_diagonal.md) |
| 17 | Iris | `multiclass` | 150 | 4 | 0 | 0.00% | 1.000 | [iris.md](datasets/iris.md) |
| 18 | Wine Recognition | `multiclass` | 178 | 13 | 0 | 0.00% | 0.967 | [wine.md](datasets/wine.md) |
| 19 | Optical Handwritten Digits | `multiclass` | 1797 | 64 | 0 | 0.00% | 0.889 | [digits.md](datasets/digits.md) |
| 20 | Glass Identification | `multiclass` | 214 | 9 | 0 | 0.00% | 0.883 | [glass.md](datasets/glass.md) |
| 21 | Vehicle Silhouettes | `multiclass` | 846 | 18 | 0 | 0.00% | 0.955 | [vehicle.md](datasets/vehicle.md) |
| 22 | Car Evaluation | `multiclass` | 1728 | 6 | 6 | 0.00% | 1.000 | [car_eval.md](datasets/car_eval.md) |
| 23 | Contraceptive Method Choice | `multiclass` | 1473 | 9 | 7 | 0.00% | 0.850 | [cmc.md](datasets/cmc.md) |
| 24 | California Housing | `regression` | 2500 | 8 | 0 | 0.00% | 0.929 | [california_housing.md](datasets/california_housing.md) |
| 25 | Diabetes Disease Progression | `regression` | 442 | 10 | 0 | 0.00% | 0.709 | [diabetes_reg.md](datasets/diabetes_reg.md) |
| 26 | Concrete Compressive Strength | `regression` | 1030 | 8 | 0 | 0.00% | 0.952 | [concrete.md](datasets/concrete.md) |
| 27 | Energy Efficiency (Heating Load) | `regression` | 768 | 8 | 0 | 0.00% | 0.357 | [energy_heat.md](datasets/energy_heat.md) |
| 28 | Abalone Age Prediction | `regression` | 4177 | 8 | 1 | 0.00% | 0.929 | [abalone.md](datasets/abalone.md) |
| 29 | Auto MPG Fuel Consumption | `regression` | 398 | 7 | 3 | 0.22% | 0.893 | [auto_mpg.md](datasets/auto_mpg.md) |
| 30 | Airfoil Self-Noise | `regression` | 1503 | 5 | 0 | 0.00% | 1.000 | [airfoil.md](datasets/airfoil.md) |

## Statistical Definitions

- **Numeric Attributes:** Arithmetic mean, sample standard deviation ($N-1$), median, first and third quartiles ($Q_1, Q_3$), interquartile range ($\mathrm{IQR} = Q_3 - Q_1$), min/max, unbiased Fisher-Pearson skewness, and unbiased excess kurtosis over non-missing observations.
- **Categorical Attributes:** Unique level count (cardinality), most frequent level (mode and percentage share), and Shannon entropy $H = -\sum p_c \log_2 p_c$ in bits.
- **Explainability Protocol:** $75\%/25\%$ split (`random_state=42`), GenBoost ($M=30$, $\eta=0.10$ classification / $0.15$ regression, $N_p=60$, $G_{\max}=15$), 80 training background instances, and 20 random feature permutations per held-out test sample.
- **Execution Environment (CPU-Only):** All experiments ran strictly on CPU (GPU acceleration disabled across all libraries) on an **AMD Ryzen 7 9700X** (8 cores / 16 threads), **64 GB RAM** (61.6 GB usable), **Windows 11**, Python `3.14.6`, NumPy `2.5.1`, Numba `0.67.0`, Scikit-Learn `1.9.0`, XGBoost `3.3.0`, LightGBM `4.6.0`, and CatBoost `1.2.10`.
