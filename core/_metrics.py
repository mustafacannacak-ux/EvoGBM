"""
EvoBoost Objective Functions and Newton-Raphson Leaf Solver Module
==================================================================

Provides first and second-order loss derivatives (Gradients - g, Hessians - h),
regularized gain evaluations, and analytic leaf weight optimization supporting
both axis-aligned and oblique decision trees.

Supported Objectives:
---------------------
1. SquaredErrorLoss: Continuous Regression (Mean Squared Error).
2. BinaryCrossEntropyLoss: Binary Classification (Log-Loss with Sigmoid).
3. SoftmaxCrossEntropyLoss: Multi-Class Classification (Softmax with Cross-Entropy).
4. CustomObjectiveLoss: Pluggable user-defined custom objectives.
"""

import numpy as np
from numba import njit, prange
from abc import ABC, abstractmethod


# =====================================================================
# 1. BASE OBJECTIVE FUNCTION INTERFACE (LOSS INTERFACE)
# =====================================================================
class BaseLoss(ABC):
    """
    Abstract interface for loss functions in gradient boosting.
    """
    @abstractmethod
    def loss(self, y_true: np.ndarray, y_raw: np.ndarray) -> float:
        """Calculates scalar loss value."""
        pass

    @abstractmethod
    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        """Calculates first-order negative gradient (g_i = dL / dy_raw)."""
        pass

    @abstractmethod
    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        """Calculates second-order Hessian derivative (h_i = d^2L / dy_raw^2)."""
        pass

    @abstractmethod
    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        """Transforms raw margin values into calibrated predictions (e.g., sigmoid/softmax)."""
        pass


# =====================================================================
# 2. SQUARED ERROR LOSS (CONTINUOUS REGRESSION)
# =====================================================================
class SquaredErrorLoss(BaseLoss):
    """
    Mean Squared Error loss: L(y, F) = 0.5 * (y - F)^2
    """
    def loss(self, y_true: np.ndarray, y_raw: np.ndarray) -> float:
        return float(0.5 * np.mean((y_true - y_raw) ** 2))

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        return (y_raw - y_true).astype(np.float32)

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        return np.ones_like(y_true, dtype=np.float32)

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        return y_raw


# =====================================================================
# 3. BINARY CROSS-ENTROPY LOSS (LOG-LOSS FOR BINARY CLASSIFICATION)
# =====================================================================
class BinaryCrossEntropyLoss(BaseLoss):
    """
    Binary Cross-Entropy (Log-Loss) with sigmoid link:
    p = 1 / (1 + exp(-F))
    g = p - y
    h = p * (1 - p)
    """
    def loss(self, y_true: np.ndarray, y_raw: np.ndarray) -> float:
        p = self.transform_raw(y_raw)
        eps = 1e-7
        p_clipped = np.clip(p, eps, 1.0 - eps)
        return float(-np.mean(y_true * np.log(p_clipped) + (1.0 - y_true) * np.log(1.0 - p_clipped)))

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        p = self.transform_raw(y_raw)
        return (p - y_true).astype(np.float32)

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        p = self.transform_raw(y_raw)
        h = p * (1.0 - p)
        return np.clip(h, 1e-6, 1.0).astype(np.float32)

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        y_clipped = np.clip(y_raw, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-y_clipped))).astype(np.float32)


# =====================================================================
# 4. MULTI-CLASS SOFTMAX CROSS-ENTROPY LOSS (K >= 3 CLASSES)
# =====================================================================
class SoftmaxCrossEntropyLoss(BaseLoss):
    """
    Multi-Class Cross-Entropy Loss with numerically stable Softmax link:
    p_{i, k} = exp(F_{i, k} - max_c F_{i, c}) / sum_c exp(F_{i, c} - max_c F_{i, c})
    L = - (1/N) * sum_i log(p_{i, y_i})
    g_{i, k} = p_{i, k} - I(y_i == k)
    h_{i, k} = max(2 * p_{i, k} * (1 - p_{i, k}), 1e-4)
    """
    def __init__(self, n_classes: int):
        self.n_classes = n_classes

    def loss(self, y_true: np.ndarray, y_raw: np.ndarray) -> float:
        p = self.transform_raw(y_raw)
        eps = 1e-7
        p_clipped = np.clip(p, eps, 1.0 - eps)
        n_samples = len(y_true)
        idx = np.arange(n_samples)
        y_int = y_true.astype(np.int64)
        true_probs = p_clipped[idx, y_int]
        return float(-np.mean(np.log(true_probs)))

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        p = self.transform_raw(y_raw)
        n_samples = len(y_true)
        y_one_hot = np.zeros((n_samples, self.n_classes), dtype=np.float32)
        y_int = y_true.astype(np.int64)
        y_one_hot[np.arange(n_samples), y_int] = 1.0
        return (p - y_one_hot).astype(np.float32)

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        p = self.transform_raw(y_raw)
        h = 2.0 * p * (1.0 - p)
        return np.clip(h, 1e-4, 2.0).astype(np.float32)

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        y_shifted = y_raw - np.max(y_raw, axis=1, keepdims=True)
        exp_vals = np.exp(y_shifted)
        sum_exp = np.sum(exp_vals, axis=1, keepdims=True)
        return (exp_vals / (sum_exp + 1e-12)).astype(np.float32)


# =====================================================================
# 5. CUSTOM OBJECTIVE LOSS WRAPPER (PLUGGABLE USER OBJECTIVES)
# =====================================================================
class CustomObjectiveLoss(BaseLoss):
    """
    Wraps an arbitrary user-defined callable:
    objective(y_true, y_pred) -> (grad, hess)
    """
    def __init__(self, custom_fn):
        self.custom_fn = custom_fn

    def loss(self, y_true: np.ndarray, y_raw: np.ndarray) -> float:
        return float(0.5 * np.mean((y_true - y_raw) ** 2))

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        grad, _ = self.custom_fn(y_true, y_raw)
        return np.asarray(grad, dtype=np.float32)

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        _, hess = self.custom_fn(y_true, y_raw)
        return np.asarray(hess, dtype=np.float32)

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        return y_raw


# =====================================================================
# 6. ANALYTIC NEWTON-RAPHSON LEAF SOLVER (OBLIQUE & AXIS-ALIGNED)
# =====================================================================
@njit(fastmath=True)
def optimize_tree_leaves_jit(
    X, feature_row, threshold_row, left_row, right_row,
    leaf_weight_row, nan_dir_row, target_sums, counts,
    smoothing_row, prior, cat_features,
    gradients, hessians, lambda_reg, gamma,
    feature_row_2=None, weight_row_1=None, weight_row_2=None,
    sample_weights=None
):
    """
    Evaluates sample traversal through a given tree structure (Oblique or Axis-Aligned),
    accumulates gradient statistics at active leaves (optionally weighted by sample_weights for GOSS),
    analytically solves optimal leaf weights w* = -G / (H + lambda) via 2nd-order Taylor expansion,
    and returns regularized tree fitness.
    """
    max_nodes = len(feature_row)
    n_samples = X.shape[0]
    has_oblique = feature_row_2 is not None

    G = np.zeros(max_nodes, dtype=np.float32)
    H = np.zeros(max_nodes, dtype=np.float32)
    sample_count = np.zeros(max_nodes, dtype=np.int32)

    for i in range(n_samples):
        node_idx = 0
        f1 = feature_row[node_idx]
        step = 0

        while f1 != -1 and step < max_nodes:
            val1 = X[i, f1]
            is_cat1 = False
            for c in range(len(cat_features)):
                if f1 == cat_features[c]:
                    is_cat1 = True
                    break

            if is_cat1:
                alpha1 = smoothing_row[node_idx]
                node_val1 = (target_sums[i, f1] + alpha1 * prior) / (counts[i, f1] + alpha1)
            else:
                node_val1 = val1

            # Oblique Linear Combination Check: w1*x1 + w2*x2 >= theta
            if has_oblique and feature_row_2[node_idx] >= 0:
                f2 = feature_row_2[node_idx]
                val2 = X[i, f2]
                is_cat2 = False
                for c in range(len(cat_features)):
                    if f2 == cat_features[c]:
                        is_cat2 = True
                        break

                if is_cat2:
                    alpha2 = smoothing_row[node_idx]
                    node_val2 = (target_sums[i, f2] + alpha2 * prior) / (counts[i, f2] + alpha2)
                else:
                    node_val2 = val2

                w1 = weight_row_1[node_idx]
                w2 = weight_row_2[node_idx]
                node_val = w1 * node_val1 + w2 * node_val2
            else:
                node_val = node_val1

            if np.isnan(node_val):
                go_right = nan_dir_row[node_idx] == 1
            else:
                go_right = node_val >= threshold_row[node_idx]

            if go_right:
                node_idx = right_row[node_idx]
            else:
                node_idx = left_row[node_idx]

            if node_idx < 0 or node_idx >= max_nodes:
                break

            f1 = feature_row[node_idx]
            step += 1

        if 0 <= node_idx < max_nodes:
            if sample_weights is not None:
                sw = sample_weights[i]
                G[node_idx] += gradients[i] * sw
                H[node_idx] += hessians[i] * sw
            else:
                G[node_idx] += gradients[i]
                H[node_idx] += hessians[i]
            sample_count[node_idx] += 1

    total_gain = 0.0
    reachable_leaves = 0

    for j in range(max_nodes):
        leaf_weight_row[j] = 0.0

    # Traverse reachable topology from root (node 0) to count structural leaves T_m
    # and solve optimal leaf weights analytically: w_j* = -G_j / (H_j + lambda)
    queue = np.empty(max_nodes, dtype=np.int32)
    head = 0
    tail = 0
    queue[tail] = 0
    tail += 1

    while head < tail:
        u = queue[head]
        head += 1
        if u < 0 or u >= max_nodes:
            continue

        if feature_row[u] == -1:
            reachable_leaves += 1
            if sample_count[u] > 0:
                denom = H[u] + lambda_reg
                w_opt = -G[u] / denom
                leaf_weight_row[u] = w_opt
                total_gain += 0.5 * (G[u] * G[u]) / denom
        else:
            lc = left_row[u]
            rc = right_row[u]
            if 0 <= lc < max_nodes and tail < max_nodes:
                queue[tail] = lc
                tail += 1
            if 0 <= rc < max_nodes and tail < max_nodes:
                queue[tail] = rc
                tail += 1

    fitness = total_gain - gamma * reachable_leaves
    return fitness, reachable_leaves


@njit(parallel=True, fastmath=True)
def optimize_population_leaves_jit(
    X, feature_mat, threshold_mat, left_mat, right_mat,
    leaf_weight_mat, nan_dir_mat, target_sums, counts,
    smoothing_mat, prior, cat_features,
    gradients, hessians, lambda_reg, gamma,
    feature_mat_2=None, weight_mat_1=None, weight_mat_2=None,
    sample_weights=None
):
    """
    Parallel population-level analytical leaf solver across all candidate chromosomes.
    """
    n_trees = feature_mat.shape[0]
    fitness_scores = np.zeros(n_trees, dtype=np.float32)
    has_oblique = feature_mat_2 is not None

    for t_idx in prange(n_trees):
        f2_row = feature_mat_2[t_idx] if has_oblique else None
        w1_row = weight_mat_1[t_idx] if has_oblique else None
        w2_row = weight_mat_2[t_idx] if has_oblique else None

        score, _ = optimize_tree_leaves_jit(
            X,
            feature_mat[t_idx],
            threshold_mat[t_idx],
            left_mat[t_idx],
            right_mat[t_idx],
            leaf_weight_mat[t_idx],
            nan_dir_mat[t_idx],
            target_sums,
            counts,
            smoothing_mat[t_idx],
            prior,
            cat_features,
            gradients,
            hessians,
            lambda_reg,
            gamma,
            feature_row_2=f2_row,
            weight_row_1=w1_row,
            weight_row_2=w2_row,
            sample_weights=sample_weights
        )
        fitness_scores[t_idx] = score

    return fitness_scores


# =====================================================================
# 7. BACKWARD COMPATIBILITY EVALUATOR
# =====================================================================
class BaseFitnessEvaluator(ABC):
    @abstractmethod
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 leaf_weights: np.ndarray, gamma: float, lambda_reg: float) -> float:
        pass


class RegularizedRMSE(BaseFitnessEvaluator):
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 leaf_weights: np.ndarray, gamma: float, lambda_reg: float) -> float:
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        active_leaves = leaf_weights[leaf_weights != 0.0]
        n_leaves = len(active_leaves)
        l0_penalty = gamma * n_leaves
        l2_penalty = 0.5 * lambda_reg * np.sum(active_leaves ** 2)
        return - (rmse + l0_penalty + l2_penalty)
