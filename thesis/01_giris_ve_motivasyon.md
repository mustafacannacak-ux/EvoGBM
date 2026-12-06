# CHAPTER 1: INTRODUCTION AND MOTIVATION

## 1.1. Problem Formulation
In machine learning applications over tabular (structured) datasets, Gradient Boosted Decision Trees (GBDT) represent the most pervasive and successful model family. Modern libraries such as XGBoost, LightGBM, and CatBoost are deployed with exceptional success across domains ranging from competitive data science (Kaggle) to industrial finance, e-commerce, and clinical healthcare systems.

However, the fundamental building block of these mainstream frameworks—the Classification and Regression Tree (CART) paradigm—is constructed via a strictly **greedy, top-down recursive splitting** strategy. This greedy heuristic introduces significant structural deficiencies:
1. At each split node, the algorithm evaluates only the single feature and threshold that maximizes the immediate split criterion (e.g., variance reduction or cross-entropy gain).
2. It remains inherently blind to superior feature interactions that could emerge in deeper downstream layers of the tree, frequently trapping the model in suboptimal **local optima**.
3. It struggles to capture complex, non-linear, or correlated multi-variable interactions (such as XOR-type relationships or tilted decision boundaries), consequently requiring excessively deep trees with high variance and diminished generalization capacity.

Conversely, population-based evolutionary heuristics such as **Genetic Algorithms (GA)** explore high-dimensional search spaces globally, possessing the inherent capacity to escape local minima. Nonetheless, evolving standalone decision trees with genetic algorithms has historically suffered from prohibitive computational costs and, in isolation, cannot rival the predictive accuracy achieved by ensemble gradient boosting.

## 1.2. Objective of the Thesis
The primary objective of this thesis is to design, implement, and empirically validate **GenBoost**: an innovative, GPU-accelerated machine learning framework that seamlessly fuses the **additive residual-correction power** of Gradient Boosting with the **global search robustness** of Genetic Algorithms.

## 1.3. Research Questions and Hypotheses
This investigation addresses the following core research questions:
* **H1:** Can weak learners evolved via global genetic search (GA) capture intricate tabular feature interactions using substantially shallower tree architectures compared to greedy CART splits?
* **H2:** Can the prohibitive computational overhead historically associated with Genetic Algorithms be compressed into industrial-grade runtimes via a Structure of Arrays (SoA) layout and massively parallel CUDA kernels?
* **H3:** How does decoupling the search process—utilizing GA for discrete topology and oblique split discovery while analytically solving continuous leaf weights via 2nd-order Newton-Raphson gradients—impact convergence velocity and predictive generalization?

## 1.4. Novelty and Core Contributions
The core scientific and engineering contributions of this work include:
1. **Sequential Evolutionary Gradient Boosting Architecture (GenBoost):** At each sequential boosting iteration, a population of decision trees is evolved using customized genetic operators (crossover, Gaussian threshold/weight mutation, and elitism) guided by pseudo-residuals.
2. **Analytic 2nd-Order Taylor Leaf Weight Solver:** Evolutionary search is liberated from the burden of searching continuous leaf values. While genetic operators navigate the combinatorial space of split features and thresholds, leaf weights are analytically solved in closed-form:
   $$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
3. **GPU-Accelerated Structure of Arrays (SoA) Substrate:** Tree populations are represented not as pointer-chasing object graphs, but as contiguous 2D memory arrays. Custom 2D-grid CUDA kernels evaluate population inferences across datasets in microseconds with zero dynamic allocations.
4. **Oblique (Bivariate Linear Hyperplane) Tree Evolution:** GenBoost natively evolves oblique linear decision rules ($w_1 x_{f_1} + w_2 x_{f_2} \ge \theta$), enabling single-cut separations of diagonal boundaries that require deep staircase approximations in standard GBDT frameworks.
5. **Production-Ready Scikit-Learn Compatibility:** The resulting library adheres strictly to SOLID and OOP principles, providing standard `fit`, `predict`, and `predict_proba` interfaces compatible with the broader Python data science ecosystem.
