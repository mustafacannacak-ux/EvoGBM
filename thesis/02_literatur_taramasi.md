# CHAPTER 2: LITERATURE REVIEW AND RELATED WORK

## 2.1. Decision Trees and Greedy Induction
Decision trees are foundational pillars of machine learning owing to their intrinsic interpretability and capacity to capture non-linear relationships (Breiman et al., 1984). Traditional decision tree induction paradigms—such as CART, ID3, and C4.5—construct tree topologies via top-down recursive binary splitting.

At each internal node, the algorithm seeks an optimal feature index $j$ and split threshold $s$ that bifurcates the local sample set into two subsets:
$$\arg\max_{j, s} \left[ L(\text{Parent}) - \left(L(\text{Left}(j, s)) + L(\text{Right}(j, s))\right) \right]$$

This induction strategy is strictly **greedy**. It optimizes solely the immediate objective gain of the local node, completely oblivious to downstream global implications. Consequently, standard decision trees are notoriously susceptible to becoming trapped in suboptimal **local minima** and exhibit high variance.

## 2.2. Gradient Boosted Decision Trees (GBDT)
Ensemble learning leverages the combined predictive power of multiple weak learners to construct an accurate and robust global predictor. AdaBoost, introduced by Freund and Schapire (1997), pioneered adaptive sample reweighting to progressively focus on previously misclassified observations.

Friedman (2001) revolutionized ensemble methodology by framing boosting as numerical optimization in function space (Functional Gradient Descent), giving rise to the Gradient Boosting Machine (GBM). At boosting step $m$, the ensemble prediction is updated additively:
$$F_m(x) = F_{m-1}(x) + \eta h_m(x)$$
where $h_m(x)$ is a weak decision tree fit to the negative pseudo-gradients of the loss function, and $\eta \in (0, 1]$ represents the shrinkage learning rate.

Chen and Guestrin (2016) introduced **XGBoost**, incorporating 2nd-order Taylor expansions with exact Hessian ($h_i$) tracking and formulating an analytically regularized objective function. Subsequently, Ke et al. (2017) presented **LightGBM**, featuring histogram-based discrete feature binning and Gradient-based One-Side Sampling (GOSS). Prokhorenkova et al. (2018) developed **CatBoost**, introducing permutation-driven Ordered Target Statistics to suppress target leakage and prediction shift.

## 2.3. Genetic Algorithms and Evolutionary Decision Trees
Genetic Algorithms (GA) are population-based stochastic optimization algorithms modeled on neo-Darwinian natural selection (Holland, 1992). In their comprehensive survey, Barros et al. (2012) demonstrated that evolutionary algorithms for decision tree induction can generate more compact trees with competitive or superior generalization relative to greedy heuristics.

In evolutionary decision tree paradigms, candidate trees are encoded as chromosomes subjected to:
* **Selection:** Preferential reproduction of high-fitness individuals.
* **Crossover:** Exchanging subtrees, branches, or decision hyperplanes between parent trees.
* **Mutation:** Perturbing split thresholds, altering feature assignments, or toggling tree topology.

However, existing literature on evolutionary decision trees has suffered from two major limitations:
1. **Computational Bottleneck:** Evaluating an entire population across full datasets over dozens of generations on standard CPUs often demands hours or days.
2. **Single-Tree Focus:** Prior investigations have focused almost exclusively on evolving a single monolithic tree; employing evolutionary trees sequentially as weak base learners within a 2nd-order GBDT framework has remained unexplored.

## 2.4. Identified Research Gap and the GenBoost Paradigm
A critical synthesis of the state-of-the-art reveals:
* GBDT algorithms are computationally swift and highly accurate, yet structurally constrained by greedy, axis-parallel splitting heuristics.
* Evolutionary decision tree frameworks offer global exploratory power, yet remain computationally sluggish and disconnected from modern Newton-Raphson boosting dynamics.

**GenBoost** resolves this dichotomy. By exploiting the massively parallel capabilities of modern GPUs (CUDA) through a specialized Structure of Arrays (SoA) layout, GenBoost removes the computational bottleneck of evolutionary search, synthesizing optimal weak decision trees globally at each boosting step.

---

## 2.5. Oblique Decision Trees and Histogram-Based GBDT Bottlenecks

### 2.5.1. Historical Trajectory: From Breiman to SPORF
The limitation of axis-parallel (orthogonal) splits in modeling correlated feature spaces was acknowledged by Breiman et al. (1984) with the proposal of CART with Linear Combinations (CART-LC). However, because searching the continuous space of hyperplanes is NP-hard, early deterministic hill-climbing heuristics frequently stagnated in local minima.

Murthy et al. (1994) introduced OC1 (Oblique Classifier 1), combining deterministic perturbation with randomized jumps. Cantú-Paz and Kamath (2003) demonstrated that Genetic Algorithms navigating the continuous weight space ($w \in \mathbb{R}^d$) via crossover and Gaussian mutation explore oblique search landscapes with substantially greater efficacy than standard gradient ascent.

At the ensemble level, Menze et al. (2011) and more recently Tomita et al. (2020) in *Nature Machine Intelligence* with SPORF (Sparse Projection Oblique Randomer Forests) confirmed that introducing random oblique projections into Random Forests markedly improves predictive accuracy.

### 2.5.2. Why Cannot XGBoost and LightGBM Evolve Oblique Splits?
The computational velocity of modern GBDTs (XGBoost, LightGBM, CatBoost) fundamentally relies on **1D pre-binned histograms**. Feature distributions are discretized into fixed bins before training, allowing constant-time split evaluations across single dimensions.

When an oblique linear combination ($w_1 x_1 + w_2 x_2 \ge \theta$) is introduced:
1. The infinite spectrum of angles ($\arctan(w_2/w_1)$) completely invalidates static 1D histograms.
2. Greedy induction heuristics cannot compute directional derivatives across non-differentiable split boundaries.
3. Consequently, XGBoost and LightGBM remain architecturally restricted to univariate, axis-aligned cuts.

GenBoost circumvents this architectural barrier through population-based evolutionary search and GPU SoA parallelism, delivering the **first framework in literature to unify Oblique Decision Tree Induction with 2nd-order Taylor Newton-Raphson Gradient Boosting**.
