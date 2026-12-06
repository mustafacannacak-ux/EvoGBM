# Literature Review Notes and Comparative Matrix
**Project:** GenBoost (Evolutionary Gradient Boosted Decision Trees)  
**Date:** 2026  

---

## 1. Analysis of Foundational Papers

### 1.1. Friedman (2001) - Greedy Function Approximation: A Gradient Boosting Machine
* **Core Principle:** Formulated boosting as numerical optimization (gradient descent) in function space. At each boosting iteration, a new weak learner (decision tree) is fit to the negative pseudo-gradients of the loss function.
* **Limitations:** Friedman's methodology relies on top-down greedy recursive binary splitting. At each internal node, the algorithm optimizes solely the immediate objective gain of a single attribute and threshold, remaining vulnerable to local optima and unable to anticipate downstream feature interactions.
* **GenBoost Positioning:** GenBoost preserves Friedman's theoretical functional gradient framework ($F_m(x) = F_{m-1}(x) + \eta h_m(x)$), but replaces greedy CART tree induction with population-based evolutionary search.

---

### 1.2. Chen & Guestrin (2016) - XGBoost: A Scalable Tree Boosting System
* **Core Principle:** Introduced 2nd-order Taylor series approximations (Gradient $g_i$ and Hessian $h_i$) to analytically derive optimal leaf weights ($w^*$) under $L_0$ and $L_2$ regularization.
* **Closed-Form Leaf Weight Equation:**
  $$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
* **Limitations:** Despite hardware optimizations, XGBoost remains strictly constrained to axis-aligned greedy splits, exhibiting high parameter sensitivity on correlated feature geometries.
* **GenBoost Integration:** GenBoost directly adopts this closed-form leaf weight solution. Consequently, the Genetic Algorithm does not waste generations searching continuous leaf values; GA optimizes discrete topology and continuous split hyperplanes, while leaf outputs are solved analytically.

---

### 1.3. Barros et al. (2012) - A Survey of Genetic Programming for Decision Tree Induction
* **Core Principle:** Comprehensive state-of-the-art survey regarding evolutionary algorithms and genetic programming for decision tree induction.
* **Findings:**
  * Evolving decision trees via genetic operators yields more compact structures with superior generalization compared to CART and C4.5.
  * Major historical bottlenecks: **Prohibitive computational runtime** and **structural tree bloat**.
* **GenBoost Resolution:**
  * Runtime bottleneck: Resolved via **Numba CUDA** 2D-grid execution over a contiguous Structure of Arrays (SoA) layout.
  * Tree bloat: Controlled via an $L_0$ leaf complexity penalty ($\gamma T$) and fixed memory topology limits.

---

### 1.4. Murthy et al. (1994) - System for Induction of Oblique Decision Trees (OC1)
* **Core Principle:** Highlighted the severe limitations of axis-parallel splits ($x_i < c$) and established the necessity of oblique linear hyperplanes ($w_1 x_1 + w_2 x_2 < c$).
* **Significance:** Separates diagonal boundaries with a single hyperplane, eliminating deep staircase approximations.
* **Connection to GenBoost:** Genetic algorithms provide a natural stochastic search mechanism to explore continuous weight vectors ($w \in \mathbb{R}^d$) without requiring differentiable split boundaries.

---

## 2. Comparative Matrix

| Algorithm | Search Strategy | Split Geometry | Leaf Optimization | Hardware Acceleration |
| :--- | :--- | :--- | :--- | :--- |
| **CART / C4.5** | Greedy Recursive | Axis-Aligned | Sample Mean / Majority Class | None (CPU) |
| **XGBoost** | Greedy (Exact / Hist) | Axis-Aligned | 2nd-Order Analytic ($w^*$) | CUDA (Histogram) |
| **LightGBM** | Greedy (GOSS + EFB) | Axis-Aligned | 2nd-Order Analytic ($w^*$) | OpenCL / CUDA |
| **Standard GP-Tree**| Evolutionary (Global Search) | Axis-Aligned / Oblique | Evolutionary / Heuristic | Rarely (Slow) |
| **GenBoost (This Work)**| **Evolutionary (GA) + Sequential Boosting** | **Axis-Aligned & Oblique** | **2nd-Order Analytic ($w^*$)** | **Numba CUDA (SoA Batched)** |
