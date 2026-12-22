# Theory & Algorithm

EvoGBM couples second-order gradient boosting with non-greedy evolutionary
induction of shallow bivariate oblique decision trees inside a five-stage
bilevel loop.

<figure class="fig-card">
  <img src="../assets/fig3_1_workflow.png" alt="EvoGBM Five-Stage Bilevel Architecture">
  <figcaption>Figure 1. Five-stage bilevel EvoGBM workflow combining outer second-order gradient boosting with inner Structure-of-Arrays evolutionary tree induction</figcaption>
</figure>

## Stage 1: Second-Order Residual Statistics

At boosting round \(m \in \{1, \dots, M\}\), given current ensemble
predictions \(\hat{y}_i^{(m-1)}\), EvoGBM computes first-order gradients
\(g_i\) and second-order Hessians \(h_i\) for squared error, binary log-loss,
\(C\)-class Softmax cross-entropy, or a user-supplied custom objective.

## Stage 2: Unit-Circle Bivariate Oblique Splits & SoA Chromosomes

Every internal node \(k\) evaluates at most two standardized features
\((f_{k,1}, f_{k,2})\) parameterized on the unit circle \(\mathbb{S}^1\):

\[\mathbf{w}_k = [\cos\phi_k,\; \sin\phi_k]^\top, \qquad \cos\phi_k \, \tilde{x}_{i,f_{k,1}} + \sin\phi_k \, \tilde{x}_{i,f_{k,2}} \ge \theta_k.\]

Parameterizing the normal vector by a single polar angle
\(\phi_k \in (-\pi, \pi]\) removes scale degeneracy and collinearity drift
between unconstrained weights.

All \(N_p\) candidate trees are packed into contiguous **Structure-of-Arrays
(SoA)** buffers of fixed slot capacity \(N_{\text{nodes}}\) (default 15 for
depth \(D = 3\), up to 8 leaves; 25 for regression). Each internal node stores:

- Feature indices \((f_{k,1}, f_{k,2})\), where `f_k2 = -1` denotes an
  axis-aligned cut and `f_k1 = -1` acts as an early-termination leaf sentinel
- Polar angle \(\phi_k\) and split threshold \(\theta_k\)
- Missing-value routing bit \(b_{k,\text{nan}} \in \{0, 1\}\)
- Per-node categorical smoothing weight \(\alpha_k \in [0.5, 8.0]\)

## Stage 3: Evolutionary Generations & Closed-Form Leaf Optimization

For any candidate tree structure \(\mathbf{C}\), the quadratic Taylor
surrogate is strictly convex in its terminal leaf weights. Instead of mutating
continuous leaf outputs, EvoGBM sums gradients \(G_j = \sum_{i \in I_j} g_i\)
and Hessians \(H_j = \sum_{i \in I_j} h_i\) across reachable leaves
\(\mathcal{T}_{\text{reach}}(\mathbf{C})\) and solves optimal leaf weights
in closed form:

\[w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \mathrm{Fitness}(\mathbf{C}) = \frac{1}{2} \sum_{j \in \mathcal{T}_{\text{reach}}(\mathbf{C})} \frac{G_j^2}{H_j + \lambda} - \gamma \, |\mathcal{T}_{\text{reach}}(\mathbf{C})|.\]

Inside the inner loop (`generations = 15`, `population_size = 60`), fused
Numba parallel JIT kernels run elitism, tournament selection
(\(k_{\text{tour}} = 3\)), binary subtree crossover (`SoAMatrixCrossover`),
and six specialized mutations:

1. `WeightGaussianMutation`: circular perturbation of polar angle \(\phi_k\)
2. `ThresholdGaussianMutation`: Gaussian perturbation of threshold \(\theta_k\)
3. `SmoothingGaussianMutation`: Gaussian perturbation of categorical \(\alpha_k\)
4. `ObliqueToggleMutation`: toggles between bivariate oblique and axis-aligned splits
5. `NaNBitFlipMutation`: flips missing-value routing bit \(b_{k,\text{nan}}\)
6. `NodeSplitMutation`: bidirectional split expansion and sentinel pruning

## Stages 4 & 5: Tree Decoding & Ensemble Update

The best-found chromosome \(\mathbf{C}_{\text{best}}\) is decoded into a
compact weak learner \(f_m\) with analytical leaf weights \(w_j^*\), and the
ensemble updates additively with shrinkage \(\eta\):

\[\hat{y}_i^{(m)} = \hat{y}_i^{(m-1)} + \eta \, f_m(\mathbf{x}_i).\]

<figure class="fig-card">
  <img src="../assets/fig4_1_evolved_oblique_tree.png" alt="Evolved depth-3 bivariate oblique decision tree example">
  <figcaption>Figure 2. Example evolved depth-3 bivariate oblique decision tree showing unit-circle split projections and closed-form terminal leaf weights</figcaption>
</figure>
