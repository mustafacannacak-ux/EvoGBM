# EvoBoost: Evolutionary Oblique Gradient Boosted Decision Trees 🚀

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/API-Scikit--Learn%20Compatible-orange.svg)](https://scikit-learn.org/)
[![Hardware](https://img.shields.io/badge/Acceleration-CUDA%20GPU%20%7C%20Numba%20CPU-brightgreen.svg)]()
[![Academic](https://img.shields.io/badge/Hacettepe%20University-Master's%20Project-red.svg)]()

> **EvoBoost** is a next-generation machine learning framework that overcomes the fundamental limitation of traditional gradient boosting libraries (XGBoost, LightGBM, CatBoost): **greedy axis-parallel splits**. By fusing **Evolutionary Algorithm-guided Oblique (Tilted: $w_1 x_1 + w_2 x_2 \ge \theta$) splits**, **2nd-order Newton-Raphson Taylor analytic leaf optimization**, **CatBoost-style Ordered Target Encoding & Ordered Boosting**, and **DART (Tree Dropout)** under a unified Structure of Arrays (SoA) GPU architecture, EvoBoost produces shallower, more generalizable, and highly interpretable models.

---

## 🌟 Why EvoBoost? (Core Innovations)

```
        CLASSIC GBDT (XGBoost / LightGBM)                       EVOBOOST OBLIQUE
              x2 ▲                                                   x2 ▲
                 │     ┌───┐                                            │       ╱
                 │  ┌──┘   └──┐                                         │      ╱ (w1*x1 + w2*x2 >= θ)
                 │──┘         └──                                       │     ╱
                 └───────────────► x1                                   └────╱──────────► x1
            (10 stair-steps, prone to overfit)                     (Single smooth hyperplane, high generalization)
```

1. **Oblique (Bivariate Linear Combination) Splits:**  
   Standard GBDT algorithms rely on 1D histograms and are strictly confined to orthogonal cuts ($x_j \ge \theta$). EvoBoost leverages genetic evolution to discover free-angle hyperplanes ($w_1 x_1 + w_2 x_2 \ge \theta$), cutting diagonal boundaries with a single node instead of deep staircase approximations.
2. **Analytic 2nd-Order Taylor Leaf Weight Solver:**  
   Traditional evolutionary decision trees search leaf weights through random mutation, rendering them prohibitively slow. EvoBoost evaluates tree chromosomes on GPU/CPU and analytically solves optimal leaf weights in $O(N)$ closed-form:
   $$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
3. **CatBoost Superpowers (Native Categorical & Ordered Boosting):**  
   - **Native DataFrame Support:** Automatically detects `string`, `category`, and `object` dtypes without requiring manual `OneHotEncoder` or `OrdinalEncoder`.
   - **Ordered Target Statistics:** Eliminates target leakage via temporal permutation tracking.
   - **Node-Level Evolutionary Smoothing:** While CatBoost fixes its smoothing prior parameter $\alpha$ globally, EvoBoost evolves an adaptive smoothing matrix per tree node.
   - **Ordered Boosting:** Option to evaluate gradients over permuted sub-models to eliminate prediction shift on small-to-medium datasets.
4. **DART (Tree Dropout) Regularization:**  
   Mitigates over-specialization by stochastically masking subsets of previous trees during boosting updates and dynamically scaling tree weights.
5. **GPU Coalesced Acceleration (CUDA SoA):**  
   Population matrices are organized in Structure of Arrays layout for zero global memory reallocation during tree traversal. Includes an automatic multi-core Numba CPU fallback.
6. **Explainable AI (Gain-Weighted Oblique Feature Importance):**  
   Attributes predictive importance using squared combination weights ($w_1^2, w_2^2$) combined with regularized leaf gains (`model.feature_importances_`).

---

## 📊 Benchmark Results

Evaluated across 6 public benchmark datasets under identical hardware conditions:

| Dataset | Task | Baseline CART | XGBoost | LightGBM | CatBoost | **EvoBoost Oblique** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Rotated Diagonal** | Classification | 92.80% | 93.07% | 92.80% | 92.80% | **94.93%** 🏆 |
| **Wisconsin Breast Cancer** | Classification | 93.71% | 95.10% | 95.80% | 95.80% | **96.50%** 🏆 (AUC: 0.997) |
| **Titanic Survival** | Classification | 83.23% | 82.93% | 83.23% | 82.62% | **84.15%** 🏆 |
| **Wine Recognition (3-Class)**| Multi-Class | 95.56% | 97.78% | 100.00% | 95.56% | **100.00%** 🏆 (F1: 1.000) |
| **Optical Digits (10-Class)** | Multi-Class | 66.44% | 92.00% | 95.11% | 91.78% | **89.78%** (F1: 0.898) |
| **Synthetic Non-Linear XOR** | Classification | 88.33% | 91.00% | 91.00% | 91.00% | **90.67%** 🤝 |
| **German Credit (Risk)** | Classification | 76.00% | 76.80% | 75.20% | 75.20% | **71.20%** |
| **California Housing** | Regression | $R^2$: 0.573 | $R^2$: 0.728 | $R^2$: 0.736 | $R^2$: 0.672 | **$R^2$: 0.700** 🚀 |

---

## 🚀 Quickstart

EvoBoost is fully compliant with the **Scikit-Learn Estimator API**:

### 1. Tabular Data with Native Categoricals and Oblique Splits
```python
import pandas as pd
from models import EvoBoostClassifier

# Raw DataFrame with mixed categorical, numerical, and missing values
df = pd.DataFrame({
    'age': [25, 42, 18, 33, None, 55],
    'city': ['Istanbul', 'Ankara', 'Izmir', 'Istanbul', 'Bursa', 'Antalya'],
    'income': [7000.0, 18000.0, 4500.0, 9200.0, 11000.0, 24000.0]
})
y = [0, 1, 0, 1, 1, 1]

clf = EvoBoostClassifier(
    n_estimators=30,            # Number of boosting trees
    learning_rate=0.15,         # Shrinkage learning rate
    booster="dart",             # "gbtree" or "dart" (tree dropout)
    oblique=True,               # Evolve tilted linear hyperplanes
    goss=True,                  # Gradient-Based One-Side Sampling
    random_state=42
)
clf.fit(df, y)
probs = clf.predict_proba(df)
```

### 2. Multi-Class Classification (Softmax Cross-Entropy)
```python
from sklearn.datasets import load_wine
from models import EvoBoostClassifier

wine = load_wine()
clf = EvoBoostClassifier(n_estimators=25, oblique=True, random_state=42)
clf.fit(wine.data, wine.target)
print("Multi-Class Probabilities:", clf.predict_proba(wine.data[:3]))
```

### 3. Standalone Zero-Dependency C-Code Export (Microsecond Inference)
```python
# Transpile fitted ensemble into pure ANSI C99 code
clf.to_c_code("model.c", function_name="evoboost_predict")

# Compile with GCC:
# gcc -O3 -shared -o model.so model.c
```


---

## 🏗️ Architecture & SOLID Design

```
evo_boost/
├── core/
│   ├── _encoder.py       # CatBoost Ordered Target Encoding & native dtype inference
│   ├── _metrics.py       # 1st & 2nd order Taylor loss derivatives & analytic leaf solver
│   ├── _genetics.py      # SoA chromosome layout & oblique genetic operators
│   ├── _evolver.py       # Generational lifecycle, elitism, culling, and selection
│   └── _cuda_engine.py   # 2D grid CUDA GPU kernel & multi-threaded CPU fallback
├── models.py             # BaseEvoBoost, EvoBoostClassifier, EvoBoostRegressor (Scikit-Learn API)
├── benchmarks/           # Comparative benchmarks and decision boundary plotting scripts
├── thesis/               # Master's thesis chapters (Markdown & BibTeX references)
└── README.md             # Project documentation and usage guide
```

---

## 📚 Citation

If you use EvoBoost in your research or applications, please cite:

```bibtex
@mastersthesis{evoboost2026,
  author  = {Nacak, Mustafa Can},
  title   = {EvoBoost: An Evolutionary Oblique Gradient Boosted Decision Tree Hybrid Framework},
  school  = {Hacettepe University Graduate School of Science and Engineering},
  year    = {2026},
  note    = {Non-Thesis Master's Graduation Project}
}
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
