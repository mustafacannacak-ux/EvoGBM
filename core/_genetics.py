"""
EvoBoost Genetic Operators and Oblique Tree Chromosome Module
=============================================================

Implements Structure of Arrays (SoA) genetic representations, specialized
mutation and crossover operators, and Numba JIT traversal routines supporting
both Axis-Aligned and Oblique (bivariate linear combination) decision trees.

Oblique Split Decision Rule:
----------------------------
At each internal decision node:
    Value = w_1 * x_{f_1} + (w_2 * x_{f_2} if f_2 >= 0 else 0)
    Branch right if Value >= theta, else branch left.
"""

import numpy as np
from numba import njit, prange
from abc import ABC, abstractmethod
from typing import Dict


# =====================================================================
# 1. NUMBA CPU PREDICTION ENGINE (OBLIQUE & AXIS-ALIGNED)
# =====================================================================
@njit(parallel=True, fastmath=True)
def predict_tree_cpu(
    X, tree_idx,
    feature_matrix, threshold_matrix,
    left_child, right_child, leaf_weights, nan_dir,
    target_sums, counts, smoothing_matrix, prior, categorical_features,
    feature_matrix_2=None, weight_matrix_1=None, weight_matrix_2=None
):
    """
    Multi-core parallel CPU tree prediction engine.
    Evaluates oblique combinations if feature_matrix_2 is provided and f_2 >= 0.
    """
    n_samples = X.shape[0]
    predictions = np.zeros(n_samples, dtype=np.float32)
    max_nodes = feature_matrix.shape[1]
    has_oblique = feature_matrix_2 is not None

    for i in prange(n_samples):
        node_idx = 0
        if node_idx < 0 or node_idx >= max_nodes:
            predictions[i] = 0.0
            continue

        f1 = feature_matrix[tree_idx, node_idx]
        step_count = 0

        while f1 != -1 and step_count < max_nodes:
            if f1 < 0 or f1 >= X.shape[1]:
                break

            # Compute primary feature value (with CatBoost Ordered Target Encoding if categorical)
            val1 = X[i, f1]
            is_cat1 = False
            for c in range(len(categorical_features)):
                if f1 == categorical_features[c]:
                    is_cat1 = True
                    break

            if is_cat1:
                alpha1 = smoothing_matrix[tree_idx, node_idx]
                tsum1 = target_sums[i, f1]
                cnt1 = counts[i, f1]
                node_val1 = (tsum1 + alpha1 * prior) / (cnt1 + alpha1)
            else:
                node_val1 = val1

            # Oblique Linear Combination Check
            if has_oblique and feature_matrix_2[tree_idx, node_idx] >= 0:
                f2 = feature_matrix_2[tree_idx, node_idx]
                val2 = X[i, f2]
                is_cat2 = False
                for c in range(len(categorical_features)):
                    if f2 == categorical_features[c]:
                        is_cat2 = True
                        break

                if is_cat2:
                    alpha2 = smoothing_matrix[tree_idx, node_idx]
                    tsum2 = target_sums[i, f2]
                    cnt2 = counts[i, f2]
                    node_val2 = (tsum2 + alpha2 * prior) / (cnt2 + alpha2)
                else:
                    node_val2 = val2

                w1 = weight_matrix_1[tree_idx, node_idx]
                w2 = weight_matrix_2[tree_idx, node_idx]
                node_value = w1 * node_val1 + w2 * node_val2
            else:
                if has_oblique and weight_matrix_1 is not None:
                    node_value = weight_matrix_1[tree_idx, node_idx] * node_val1
                else:
                    node_value = node_val1

            # Branch Routing (with NaN handling)
            if np.isnan(node_value):
                go_right = nan_dir[tree_idx, node_idx] == 1
            else:
                go_right = node_value >= threshold_matrix[tree_idx, node_idx]

            if go_right:
                node_idx = right_child[tree_idx, node_idx]
            else:
                node_idx = left_child[tree_idx, node_idx]

            if node_idx < 0 or node_idx >= max_nodes:
                break

            f1 = feature_matrix[tree_idx, node_idx]
            step_count += 1

        if 0 <= node_idx < max_nodes:
            predictions[i] = leaf_weights[tree_idx, node_idx]
        else:
            predictions[i] = 0.0

    return predictions


# =====================================================================
# 2. ABSTRACT GENETIC OPERATOR (OCP)
# =====================================================================
class GeneticOperator(ABC):
    """Abstract base class for all genetic operators."""
    @abstractmethod
    def apply(self, matrices: Dict[str, np.ndarray], **kwargs) -> None:
        pass


# =====================================================================
# 3. NUMBA JIT GENETIC PRIMITIVES
# =====================================================================
@njit(fastmath=True)
def _jit_crossover(matrix, child_idx, parent2_idx, split_pt):
    for i in range(split_pt, matrix.shape[1]):
        matrix[child_idx, i] = matrix[parent2_idx, i]


@njit(fastmath=True)
def _jit_threshold_mutate(thresholds, mutation_rate, noise_scale):
    for i in range(len(thresholds)):
        if np.random.rand() < mutation_rate:
            thresholds[i] += np.random.normal(0.0, noise_scale)


@njit(fastmath=True)
def _jit_weight_mutate(w1, w2, mutation_rate, noise_scale):
    """
    Mutates oblique hyperplane weights (w1, w2) via Gaussian noise
    and normalizes onto the unit sphere for numerical stability.
    """
    for i in range(len(w1)):
        if np.random.rand() < mutation_rate:
            w1[i] += np.random.normal(0.0, noise_scale)
            norm = np.sqrt(w1[i] * w1[i] + w2[i] * w2[i])
            if norm > 1e-6:
                w1[i] /= norm
                w2[i] /= norm

        if np.random.rand() < mutation_rate:
            w2[i] += np.random.normal(0.0, noise_scale)
            norm = np.sqrt(w1[i] * w1[i] + w2[i] * w2[i])
            if norm > 1e-6:
                w1[i] /= norm
                w2[i] /= norm


@njit(fastmath=True)
def _jit_nan_mutate(nan_dirs, mutation_rate):
    for i in range(len(nan_dirs)):
        if np.random.rand() < mutation_rate:
            nan_dirs[i] = 1 - nan_dirs[i]


@njit(fastmath=True)
def get_tree_topology(feature_mat, left_mat, right_mat, max_nodes):
    """
    Performs safe bounded Breadth-First Search (BFS) to identify active leaves
    and the highest node index currently in use.
    """
    active_leaves = np.zeros(max_nodes, dtype=np.int32)
    leaf_count = 0
    max_idx = 0

    queue = np.zeros(max_nodes * 4, dtype=np.int32)
    head = 0
    tail = 0

    queue[tail] = 0
    tail += 1

    while head < tail and head < len(queue):
        curr = queue[head]
        head += 1

        if curr < 0 or curr >= max_nodes:
            continue

        if curr > max_idx:
            max_idx = curr

        if feature_mat[curr] == -1:
            if leaf_count < max_nodes:
                active_leaves[leaf_count] = curr
                leaf_count += 1
        else:
            left_c = left_mat[curr]
            right_c = right_mat[curr]

            if 0 <= left_c < max_nodes and tail < len(queue) - 1:
                queue[tail] = left_c
                tail += 1
            if 0 <= right_c < max_nodes and tail < len(queue) - 1:
                queue[tail] = right_c
                tail += 1

    return active_leaves[:leaf_count], max_idx


# =====================================================================
# 4. CONCRETE OPERATOR CLASSES
# =====================================================================
class SoAMatrixCrossover(GeneticOperator):
    """Single-point crossover across all Structure of Arrays matrices."""
    def apply(self, matrices: Dict[str, np.ndarray], parent1_idx: int, parent2_idx: int,
              crossover_point: int) -> None:
        for key in matrices:
            _jit_crossover(matrices[key], parent1_idx, parent2_idx, crossover_point)


class ThresholdGaussianMutation(GeneticOperator):
    """Applies zero-mean Gaussian perturbation to split thresholds."""
    def __init__(self, mutation_rate: float, noise_scale: float = 0.1):
        self.mutation_rate = mutation_rate
        self.noise_scale = noise_scale

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        _jit_threshold_mutate(
            matrices['threshold_matrix'][tree_idx],
            self.mutation_rate, self.noise_scale
        )


class WeightGaussianMutation(GeneticOperator):
    """Mutates oblique linear combination weights (w1, w2)."""
    def __init__(self, mutation_rate: float, noise_scale: float = 0.15):
        self.mutation_rate = mutation_rate
        self.noise_scale = noise_scale

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        if 'weight_matrix_1' in matrices and 'weight_matrix_2' in matrices:
            _jit_weight_mutate(
                matrices['weight_matrix_1'][tree_idx],
                matrices['weight_matrix_2'][tree_idx],
                self.mutation_rate,
                self.noise_scale
            )


class ObliqueToggleMutation(GeneticOperator):
    """
    Stochastically converts an axis-aligned split into an oblique split
    or reduces an oblique split back into an axis-aligned split.
    """
    def __init__(self, mutation_rate: float, n_features: int):
        self.mutation_rate = mutation_rate
        self.n_features = n_features

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        if 'feature_matrix_2' not in matrices:
            return

        f1_mat = matrices['feature_matrix'][tree_idx]
        f2_mat = matrices['feature_matrix_2'][tree_idx]
        w1_mat = matrices['weight_matrix_1'][tree_idx]
        w2_mat = matrices['weight_matrix_2'][tree_idx]

        for node_idx in range(len(f1_mat)):
            if f1_mat[node_idx] != -1 and np.random.rand() < self.mutation_rate:
                if f2_mat[node_idx] == -1:
                    # Upgrade to oblique split with random orientation
                    f2 = np.random.randint(0, self.n_features)
                    if f2 != f1_mat[node_idx]:
                        f2_mat[node_idx] = f2
                        angle = np.random.uniform(0, 2 * np.pi)
                        w1_mat[node_idx] = np.cos(angle)
                        w2_mat[node_idx] = np.sin(angle)
                else:
                    # Downgrade to standard axis-aligned split
                    f2_mat[node_idx] = -1
                    w1_mat[node_idx] = 1.0
                    w2_mat[node_idx] = 0.0


class NaNBitFlipMutation(GeneticOperator):
    """Stochastically flips missing value (NaN) default branch direction."""
    def __init__(self, mutation_rate: float):
        self.mutation_rate = mutation_rate

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        _jit_nan_mutate(matrices['nan_direction_matrix'][tree_idx], self.mutation_rate)


class NodeSplitMutation(GeneticOperator):
    """
    Dynamically grows tree depth by converting an active leaf node
    into an internal decision node with two fresh leaf children.
    """
    def __init__(self, mutation_rate: float, max_nodes: int, n_features: int):
        self.mutation_rate = mutation_rate
        self.max_nodes = max_nodes
        self.n_features = n_features

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        if np.random.rand() > self.mutation_rate:
            return

        f_mat = matrices['feature_matrix'][tree_idx]
        l_mat = matrices['left_child_matrix'][tree_idx]
        r_mat = matrices['right_child_matrix'][tree_idx]
        t_mat = matrices['threshold_matrix'][tree_idx]
        w_mat = matrices['leaf_weight_matrix'][tree_idx]
        n_mat = matrices['nan_direction_matrix'][tree_idx]

        active_leaves, max_used_idx = get_tree_topology(f_mat, l_mat, r_mat, self.max_nodes)

        if max_used_idx + 2 >= self.max_nodes or len(active_leaves) == 0:
            return

        target_leaf = np.random.choice(active_leaves)

        new_left_idx = max_used_idx + 1
        new_right_idx = max_used_idx + 2

        if new_right_idx >= self.max_nodes:
            return

        # Convert selected leaf to internal decision node
        f_mat[target_leaf] = np.random.randint(0, self.n_features)
        t_mat[target_leaf] = np.random.randn()
        n_mat[target_leaf] = np.random.randint(0, 2)
        l_mat[target_leaf] = new_left_idx
        r_mat[target_leaf] = new_right_idx

        # Initialize oblique entries if applicable
        if 'feature_matrix_2' in matrices:
            matrices['feature_matrix_2'][tree_idx, target_leaf] = -1
            matrices['weight_matrix_1'][tree_idx, target_leaf] = 1.0
            matrices['weight_matrix_2'][tree_idx, target_leaf] = 0.0

            matrices['feature_matrix_2'][tree_idx, new_left_idx] = -1
            matrices['feature_matrix_2'][tree_idx, new_right_idx] = -1
            matrices['weight_matrix_1'][tree_idx, new_left_idx] = 1.0
            matrices['weight_matrix_1'][tree_idx, new_right_idx] = 1.0
            matrices['weight_matrix_2'][tree_idx, new_left_idx] = 0.0
            matrices['weight_matrix_2'][tree_idx, new_right_idx] = 0.0

        # Define fresh leaf nodes
        f_mat[new_left_idx] = -1
        f_mat[new_right_idx] = -1
        w_mat[new_left_idx] = 0.0
        w_mat[new_right_idx] = 0.0
