# Theory & Algorithm

EvoGBM is second-order gradient boosting in which a genetic algorithm builds
each tree. This page follows one boosting round through its five stages.

<figure class="fig-card" markdown="span">
  ![One boosting round: gradients, initial population, search, best tree, update](assets/workflow-light.svg#only-light)
  ![One boosting round: gradients, initial population, search, best tree, update](assets/workflow-dark.svg#only-dark)
  <figcaption>One boosting round with the default settings. With three or more classes, every class gets its own tree in each round.</figcaption>
</figure>

## Stage 1: Gradients

Before round \(m\), EvoGBM computes the gradient \(g_i\) and the Hessian \(h_i\)
of the loss at the current prediction \(\hat{y}_i^{(m-1)}\). Squared error,
binary log-loss and \(C\)-class Softmax cross-entropy are built in, and you can
pass your own objective. For Softmax the Hessian is replaced by a diagonal upper
bound, \(2p(1-p)\).

## Stage 2: Trees and the initial population

Node \(k\) tests at most two standardized features. Their weights lie on the
unit circle, so one angle \(\phi_k\) describes both:

\[\cos\phi_k \, \tilde{x}_{f_{k,1}} + \sin\phi_k \, \tilde{x}_{f_{k,2}} \ge \theta_k.\]

The angle belongs to the weight vector, which is perpendicular to the split line.
Each node stores

- two feature indices. Without a second feature the split is an ordinary
  one-feature split, and without a first feature the node is a leaf;
- the angle \(\phi_k\) and the threshold \(\theta_k\);
- the side that missing values go to;
- a smoothing weight \(\alpha_k\) for categorical features, between 0.5 and 8 by default.

All trees of the population have the same number of node slots, `max_nodes`, and
are stored as flat arrays. The default of 15 slots allows depth 3 and 8 leaves.
The population starts with random trees of every depth that fits.

## Stage 3: Search

For a fixed tree the second-order approximation of the loss has a closed-form
optimum. With \(G_j\) and \(H_j\) as the sums of \(g_i\) and \(h_i\) in leaf
\(j\), and \(T\) as the number of reachable leaves:

\[w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \mathrm{Fitness} = \frac{1}{2} \sum_{j=1}^{T} \frac{G_j^2}{H_j + \lambda} - \gamma T.\]

The search therefore never mutates leaf values. In each of the 15 generations
the best 10% of the 60 trees are kept unchanged. The remaining trees are bred
from parents that win a tournament of three:

- **Crossover** copies the first parent and replaces one subtree with the same
  subtree of the second parent.
- **Mutation** uses six operators. The rate starts at 0.08 and falls to 30% of
  that value in the last generation.

| Operator | What it changes |
| :--- | :--- |
| `WeightGaussianMutation` | rotates the split angle |
| `ThresholdGaussianMutation` | shifts the threshold |
| `SmoothingGaussianMutation` | changes the smoothing of categorical features |
| `ObliqueToggleMutation` | replaces a feature or drops the second one |
| `NaNBitFlipMutation` | switches the side of missing values |
| `NodeSplitMutation` | splits a leaf or removes a split |

## Stages 4 and 5: Best tree and update

The best tree seen in any generation joins the ensemble, scaled by the learning
rate \(\eta\):

\[\hat{y}_i^{(m)} = \hat{y}_i^{(m-1)} + \eta \, f_m(\mathbf{x}_i).\]

It is the best tree the search has found, not a proven optimum.

<figure class="fig-card" markdown="span">
  ![A fitted tree with seven splits and eight leaves](assets/evolved-tree-light.svg#only-light)
  ![A fitted tree with seven splits and eight leaves](assets/evolved-tree-dark.svg#only-dark)
  <figcaption>The tree of boosting round 6 on the Breast Cancer data. Splits act on standardized features, and leaves show their contribution to the log-odds. It was chosen because all 8 leaves are in use; the trees of this model have 6.5 leaves on average.</figcaption>
</figure>
