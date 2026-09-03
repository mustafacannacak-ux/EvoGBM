# CHAPTER 3: METHODOLOGY AND MATHEMATICAL FORMULATION

## 3.1. Architectural Overview
EvoBoost is a hybrid ensemble framework founded on the theoretical synthesis of Gradient Boosted Decision Trees (GBDT) and Genetic Algorithms (GA). Instead of employing greedy, top-down recursive binary splitting (CART), EvoBoost identifies at each boosting iteration the decision tree chromosome that maximizes the reduction of the loss function's pseudo-residuals through population-based evolutionary search.

The following flowchart outlines the construction of an ensemble of $M$ sequential trees:

```
Input Data (X, y)
    │
    ▼
[Base Prediction F_0] ──► (Log-Odds for Classification / Target Mean for Regression)
    │
    ▼
FOR EACH BOOSTING ITERATION m = 1 to M:
    │
    ├──► 1. Compute 1st and 2nd Order Loss Derivatives:
    │       g_i = ∂L/∂F(x_i),  h_i = ∂²L/∂F(x_i)²
    │
    ├──► 2. Initialize Tree Population in Structure of Arrays (SoA) Layout
    │
    ├──► 3. EVOLUTIONARY GENERATIONS LOOP (G Generations):
    │       ├── Closed-Form Newton-Raphson Leaf Weight Optimization:
    │       │     w_j* = - ∑ g_i / (∑ h_i + λ)
    │       ├── Fitness (Gain) Evaluation:
    │       │     Gain = 0.5 * ∑ [ (∑ g_i)² / (∑ h_i + λ) ] - γ * T
    │       ├── Selection & Elitism (Top 10% preserved unchanged)
    │       ├── Structure-Preserving Crossover
    │       └── Genetic Mutations (Thresholds, Oblique Weights, Dynamic Node Splits, NaNs)
    │
    ├──► 4. Select Winning Tree Chromosome (h_m)
    │
    └──► 5. Additive Ensemble Update:
            F_m(x) = F_{m-1}(x) + η * h_m(x)
```

## 3.2. Mathematical Formulation

### 3.2.1. Objective Function and 2nd-Order Taylor Expansion
At boosting step $m$, the regularized objective function to be minimized is:
$$\mathcal{L}^{(m)} = \sum_{i=1}^n L\left(y_i, F_{m-1}(x_i) + h_m(x_i)\right) + \Omega(h_m)$$

where $\Omega(h_m)$ penalizes tree structural complexity:
$$\Omega(h_m) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$
* $T$: Total number of active leaves ($L_0$ penalty).
* $w_j$: Continuous prediction output of leaf $j$ ($L_2$ penalty).
* $\gamma, \lambda$: Regularization hyperparameters.

Applying a second-order Taylor expansion to the loss function around the current prediction $F_{m-1}(x_i)$:
$$\tilde{\mathcal{L}}^{(m)} \approx \sum_{i=1}^n \left[ g_i h_m(x_i) + \frac{1}{2} h_i h_m^2(x_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$

where $g_i$ and $h_i$ denote the first-order (gradient) and second-order (Hessian) derivatives:
$$g_i = \left[ \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)} \right]_{F=F_{m-1}}, \quad h_i = \left[ \frac{\partial^2 L(y_i, F(x_i))}{\partial F(x_i)^2} \right]_{F=F_{m-1}}$$

### 3.2.2. Closed-Form Analytic Leaf Optimization
Let $I_j = \{i \mid q(x_i) = j\}$ denote the subset of data samples routed to leaf $j$. Grouping the objective summation over the disjoint leaf partitions yields:
$$\tilde{\mathcal{L}}^{(m)} = \sum_{j=1}^T \left[ \left(\sum_{i \in I_j} g_i\right) w_j + \frac{1}{2} \left(\sum_{i \in I_j} h_i + \lambda\right) w_j^2 \right] + \gamma T$$

This formulation is strictly convex with respect to each independent leaf weight $w_j$. Setting the partial derivative to zero yields the unique optimal leaf weight in closed form:
$$\frac{\partial \tilde{\mathcal{L}}}{\partial w_j} = \left(\sum_{i \in I_j} g_i\right) + \left(\sum_{i \in I_j} h_i + \lambda\right) w_j = 0$$

$$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$

Substituting $w_j^*$ back into the objective yields the regularized gain (fitness) of tree $h_m$:
$$\text{Fitness}(h_m) = \frac{1}{2} \sum_{j=1}^T \frac{\left(\sum_{i \in I_j} g_i\right)^2}{\sum_{i \in I_j} h_i + \lambda} - \gamma T$$

## 3.3. Chromosome Representation and Genetic Operators

### 3.3.1. Structure of Arrays (SoA) Matrix Chromosome Layout
Traditional genetic programming represents decision trees as recursively linked pointer nodes. In modern parallel computing environments, this pointer-chasing paradigm induces severe CPU cache invalidation and massive GPU warp divergence.

EvoBoost represents an entire population of $P$ trees as contiguous Structure of Arrays (SoA) memory blocks:
* `feature_matrix` $[P \times N_{\text{nodes}}]$: Primary feature indices for decision nodes ($-1$ for leaves).
* `threshold_matrix` $[P \times N_{\text{nodes}}]$: Continuous split thresholds ($s \in \mathbb{R}$).
* `left_child_matrix`, `right_child_matrix` $[P \times N_{\text{nodes}}]$: Topological child indices.
* `leaf_weight_matrix` $[P \times N_{\text{nodes}}]$: Analytically solved leaf weights ($w^*$).
* `nan_direction_matrix` $[P \times N_{\text{nodes}}]$: Default routing direction for missing values ($0$: left, $1$: right).
* `smoothing_matrix` $[P \times N_{\text{nodes}}]$: Node-level adaptive target encoding prior smoothing parameter ($\alpha$).

### 3.3.2. Genetic Operators
1. **Elitist Selection:** Population individuals are ranked by their regularized gain; the top 10% elite trees are transferred unchanged to the subsequent generation.
2. **Culling and Sub-Ensemble Crossover:** The lowest-performing 50% of the population is culled. Offspring are synthesized by swapping sub-tree slices between elite parents and surviving individuals.
3. **Gaussian Threshold Mutation:** Split thresholds are perturbed by zero-mean Gaussian noise: $s' = s + \mathcal{N}(0, \sigma^2)$.
4. **Dynamic Node Split Mutation:** An active leaf node is stochastically selected and converted into an internal decision node with two new child leaves, dynamically expanding tree depth.

---

## 3.4. Oblique Decision Tree Formulation

### 3.4.1. Beyond Axis-Parallel Partitions
Standard CART and GBDT formulations evaluate univariate predicates of the form $x_j \ge \theta$. This restricts partition boundaries to orthogonal hyperplanes. In domains characterized by correlated features, axis-aligned trees are forced to approximate smooth linear boundaries with deep staircase topologies.

EvoBoost formulates a sparse bivariate oblique split rule:
$$\mathbf{w}^T \mathbf{x} = w_1 \cdot x_{f_1} + w_2 \cdot x_{f_2} \ge \theta$$

where:
* $f_1, f_2 \in \{0, 1, \dots, d-1\}$: Chosen feature indices (if $f_2 = -1$, the node simplifies to an orthogonal univariate cut).
* $w_1, w_2 \in \mathbb{R}$: Hyperplane orientation weights (normalized such that $\|\mathbf{w}\|_2 = 1$).
* $\theta \in \mathbb{R}$: Split threshold.

### 3.4.2. Evolutionary Search in Oblique Continuous Space
Optimizing the tuple $(f_1, f_2, w_1, w_2, \theta)$ across high-dimensional feature spaces is a non-differentiable NP-hard problem. EvoBoost navigates this landscape via two specialized operators:
1. **Weight Gaussian Mutation:** Perturbs the weight vector $\mathbf{w}' = \mathbf{w} + \mathcal{N}(0, \sigma^2)$ and normalizes it onto the unit circle, smoothly rotating the separating hyperplane.
2. **Oblique Toggle Mutation:** Stochastically introduces or removes a second feature at decision nodes, allowing the evolutionary process to autonomously balance model sparsity with oblique expressive capacity.

---

## 3.5. DART (Dropouts meet Multiple Additive Trees) Integration

### 3.5.1. Over-Specialization in Standard GBDT
Standard gradient boosting builds trees additively: $F_m(x) = F_{m-1}(x) + \eta h_m(x)$. In this regime, early trees capture the predominant statistical signal, determining the bulk of the predictions. Subsequent trees focus almost entirely on fine residual noise, resulting in:
1. Marginalized contributions from late-stage trees.
2. Heightened vulnerability to overfitting on training noise.

### 3.5.2. Evolutionary DART Mechanism
EvoBoost incorporates the DART regularization framework (Rashmi & Gilad-Bachrach, 2016). At boosting iteration $m$:
1. **Stochastic Tree Dropout:** A random subset $\mathcal{D} \subset \{0, \dots, m-1\}$ of size $k$ is temporarily dropped from the current ensemble.
2. **Sub-Ensemble Residual Calculation:** Gradients and Hessians are calculated against the predictions of the retained sub-ensemble:
   $$\hat{F}_{\setminus \mathcal{D}}(x) = F_0 + \eta \sum_{j \notin \mathcal{D}} a_j \cdot h_j(x)$$
   The new oblique tree $h_m(x)$ is evolved to counteract this amplified structural error.
3. **Weight Normalization and Shrinkage:** To preserve ensemble scale, tree weights are normalized:
   $$a_m = \frac{1}{k + 1}$$
   $$\forall j \in \mathcal{D}, \quad a_j \leftarrow a_j \times \frac{k}{k + 1}$$

This mechanism prevents individual trees from dominating the ensemble, ensuring balanced contributions and elevating out-of-sample generalization.

---

## 3.6. Multi-Class Classification via Vectorized Softmax Cross-Entropy

For datasets comprising $K \ge 3$ discrete classes, EvoBoost formulates a multi-channel boosting architecture maintaining $K$ independent logit margins: $\mathbf{F}(x) = [F_0(x), F_1(x), \dots, F_{K-1}(x)]^T \in \mathbb{R}^K$.

### 3.6.1. Probability Calibration and Loss Formulation
Calibrated class probabilities are obtained via a numerically stabilized Softmax link:
$$p_{i, k} = \frac{\exp\left(F_{i, k} - \max_{c} F_{i, c}\right)}{\sum_{c=0}^{K-1} \exp\left(F_{i, c} - \max_{c} F_{i, c}\right)}$$

The multi-class cross-entropy loss across $N$ observations is:
$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^N \sum_{k=0}^{K-1} \mathbb{I}(y_i = k) \ln(p_{i, k})$$

### 3.6.2. Channel-Wise Gradient and Hessian Decomposition
The first- and second-order derivatives with respect to margin $F_{i, k}$ decompose cleanly:
$$g_{i, k} = \frac{\partial \mathcal{L}}{\partial F_{i, k}} = p_{i, k} - \mathbb{I}(y_i = k)$$
$$h_{i, k} = \frac{\partial^2 \mathcal{L}}{\partial F_{i, k}^2} = p_{i, k}(1 - p_{i, k})$$

At each boosting iteration $m$, the population evolver executes $K$ distinct evolutionary cycles, producing $K$ candidate oblique trees $\{h_{m, 0}, \dots, h_{m, K-1}\}$, each independently minimizing residual error along its respective class channel.

---

## 3.7. Gradient-Based One-Side Sampling (GOSS)

To accelerate evolutionary fitness evaluation over large-scale datasets while preserving mathematical unbiasedness, EvoBoost implements Gradient-Based One-Side Sampling (GOSS; Ke et al., 2017).

### 3.7.1. Theoretical Rationale
Observations with large absolute gradients $|g_i|$ represent under-fitted instances contributing substantially to information gain. Conversely, observations with small gradients are already well-trained. Uniform subsampling degrades training signal, whereas purely greedy gradient selection distorts the empirical data distribution.

### 3.7.2. GOSS Algorithm in Genetic Evolution
1. Given gradients $\{g_1, \dots, g_N\}$, instances are sorted in descending order of gradient magnitude $|g_i|$.
2. An elite subset $A$ comprising the top $a \times 100\%$ instances is retained.
3. From the remaining $(1 - a) \times 100\%$ instances, a random subset $B$ of size $b \times 100\%$ is stochastically sampled.
4. To restore distribution balance during leaf statistic accumulation, instances in subset $B$ receive the weight multiplier $\frac{1 - a}{b}$:
   $$G_j = \sum_{i \in I_j \cap A} g_i + \sum_{i \in I_j \cap B} \frac{1 - a}{b} g_i$$
   $$H_j = \sum_{i \in I_j \cap A} h_i + \sum_{i \in I_j \cap B} \frac{1 - a}{b} h_i$$

This preserves unbiased variance while reducing sample traversal volume by $(1 - a - b) \times 100\%$.

---

## 3.8. Standalone Zero-Dependency C-Code Compilation Architecture

To support ultra-low-latency edge scoring, high-frequency inference, and bare-metal embedded execution, EvoBoost features a direct ANSI C99 transpiler (`to_c_code`).

The transpiler parses the trained ensemble topology, inlining:
1. Feature normalization coefficients (Z-score mean and scale vectors).
2. Oblique hyperplane dot-products: $\text{val} = w_1 x_{f_1} + w_2 x_{f_2}$.
3. Missing value NaN branch routing.
4. Hard-coded leaf return weights.
5. Calibrated activation link functions (Sigmoid for binary, Softmax for multiclass).

The resulting `.c` code compiles with zero external dependencies via any standards-compliant C compiler (`gcc -O3 -shared -o model.so model.c`), delivering sub-microsecond inference.

