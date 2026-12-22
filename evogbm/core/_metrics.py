"""
EvoGBM Objective Functions and Newton-Raphson Leaf Solver Module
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

from abc import ABC, abstractmethod
from typing import Callable, Optional, Tuple
import numpy as np
from numba import njit, prange


# =====================================================================
# 1. BASE OBJECTIVE FUNCTION INTERFACE (LOSS INTERFACE)
# =====================================================================
class BaseLoss(ABC):
    """Abstract interface for loss functions in gradient boosting."""

    @abstractmethod
    def loss(
        self, y_true: np.ndarray, y_raw: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> float:
        """Calculates scalar loss value."""
        pass

    @abstractmethod
    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        """Compute first-order gradient with respect to raw margin predictions."""
        pass

    @abstractmethod
    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        """Compute second-order Hessian with respect to raw margin predictions."""
        pass

    def grad_hess(self, y_true: np.ndarray, y_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates both first- and second-order derivatives in one pass."""
        return self.gradient(y_true, y_raw), self.hessian(y_true, y_raw)

    @abstractmethod
    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        """Transforms raw margin values into calibrated predictions."""
        pass


# =====================================================================
# 2. SQUARED ERROR LOSS (CONTINUOUS REGRESSION)
# =====================================================================
class SquaredErrorLoss(BaseLoss):
    """Half mean squared error loss for continuous regression.

    Computes `0.5 * (y - F)**2` with gradient `F - y` and unit Hessian `1.0`.
    """

    def loss(
        self, y_true: np.ndarray, y_raw: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> float:
        sq_err = (y_true - y_raw) ** 2
        if sample_weight is None:
            return float(0.5 * np.mean(sq_err))
        return float(0.5 * np.average(sq_err, weights=sample_weight))

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        return (y_raw - y_true).astype(np.float32)

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        return np.ones_like(y_true, dtype=np.float32)

    def grad_hess(self, y_true: np.ndarray, y_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        grad = (y_raw - y_true).astype(np.float32)
        hess = np.ones_like(y_true, dtype=np.float32)
        return grad, hess

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        return y_raw


# =====================================================================
# 3. BINARY CROSS-ENTROPY LOSS (LOG-LOSS FOR BINARY CLASSIFICATION)
# =====================================================================
class BinaryCrossEntropyLoss(BaseLoss):
    """Binary cross-entropy (log-loss) with clamped sigmoid link.

    Maps raw margins `F` via `p = 1 / (1 + exp(-clip(F, -30, 30)))` with
    gradient `p - y` and Hessian `clip(p * (1 - p), 1e-6, 1.0)`.
    """

    def loss(
        self, y_true: np.ndarray, y_raw: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> float:
        p = self.transform_raw(y_raw)
        eps = 1e-7
        p_clipped = np.clip(p, eps, 1.0 - eps)
        losses = -(y_true * np.log(p_clipped) + (1.0 - y_true) * np.log(1.0 - p_clipped))
        if sample_weight is None:
            return float(np.mean(losses))
        return float(np.average(losses, weights=sample_weight))

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        p = self.transform_raw(y_raw)
        return (p - y_true).astype(np.float32)

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        p = self.transform_raw(y_raw)
        h = p * (1.0 - p)
        return np.clip(h, 1e-6, 1.0).astype(np.float32)

    def grad_hess(self, y_true: np.ndarray, y_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = self.transform_raw(y_raw)
        grad = (p - y_true).astype(np.float32)
        hess = np.clip(p * (1.0 - p), 1e-6, 1.0).astype(np.float32)
        return grad, hess

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        y_clipped = np.clip(y_raw, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-y_clipped))).astype(np.float32)


# =====================================================================
# 4. MULTI-CLASS SOFTMAX CROSS-ENTROPY LOSS (K >= 3 CLASSES)
# =====================================================================
class SoftmaxCrossEntropyLoss(BaseLoss):
    """Multi-class cross-entropy loss with numerically stable Softmax link.

    Uses the standard diagonal upper-bound Hessian
    `clip(2 * p * (1 - p), 1e-4, 1.0)` per class channel.

    Parameters
    ----------
    n_classes : int
        Number of target classes (`>= 3`).
    """

    def __init__(self, n_classes: int):
        self.n_classes = n_classes

    def loss(
        self, y_true: np.ndarray, y_raw: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> float:
        p = self.transform_raw(y_raw)
        eps = 1e-7
        p_clipped = np.clip(p, eps, 1.0 - eps)
        n_samples = len(y_true)
        idx = np.arange(n_samples)
        y_int = y_true.astype(np.int64)
        true_probs = p_clipped[idx, y_int]
        losses = -np.log(true_probs)
        if sample_weight is None:
            return float(np.mean(losses))
        return float(np.average(losses, weights=sample_weight))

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

    def grad_hess(self, y_true: np.ndarray, y_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = self.transform_raw(y_raw)
        n_samples = len(y_true)
        y_one_hot = np.zeros((n_samples, self.n_classes), dtype=np.float32)
        y_int = y_true.astype(np.int64)
        y_one_hot[np.arange(n_samples), y_int] = 1.0
        grad = (p - y_one_hot).astype(np.float32)
        hess = np.clip(2.0 * p * (1.0 - p), 1e-4, 2.0).astype(np.float32)
        return grad, hess

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        y_shifted = y_raw - np.max(y_raw, axis=1, keepdims=True)
        exp_vals = np.exp(y_shifted)
        sum_exp = np.sum(exp_vals, axis=1, keepdims=True)
        return (exp_vals / (sum_exp + 1e-12)).astype(np.float32)


# =====================================================================
# 5. CUSTOM OBJECTIVE LOSS WRAPPER (PLUGGABLE USER OBJECTIVES)
# =====================================================================
class CustomObjectiveLoss(BaseLoss):
    """Adapter wrapping a user-supplied differentiable objective callable.

    Parameters
    ----------
    custom_fn : callable
        Function with signature `custom_fn(y_true, y_raw) -> (grad, hess)`.
    loss_fn : callable or None, default=None
        Optional scalar evaluation function `loss_fn(y_true, y_raw) -> float`.
        Falls back to half mean squared error when omitted.
    """

    def __init__(self, custom_fn: Callable, loss_fn: Optional[Callable] = None):
        self.custom_fn = custom_fn
        self.loss_fn = loss_fn

    def loss(
        self, y_true: np.ndarray, y_raw: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> float:
        if self.loss_fn is not None:
            return float(self.loss_fn(y_true, y_raw))
        sq_err = (y_true - y_raw) ** 2
        if sample_weight is None:
            return float(0.5 * np.mean(sq_err))
        return float(0.5 * np.average(sq_err, weights=sample_weight))

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        grad, _ = self.custom_fn(y_true, y_raw)
        return np.asarray(grad, dtype=np.float32)

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        _, hess = self.custom_fn(y_true, y_raw)
        return np.asarray(hess, dtype=np.float32)

    def grad_hess(self, y_true: np.ndarray, y_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        grad, hess = self.custom_fn(y_true, y_raw)
        return np.asarray(grad, dtype=np.float32), np.asarray(hess, dtype=np.float32)

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        return y_raw


# =====================================================================
# 6. ANALYTIC NEWTON-RAPHSON LEAF SOLVER (OBLIQUE & AXIS-ALIGNED)
# =====================================================================
# NOTE: fastmath=True MUST NOT be used here because -ffinite-math-only allows
# LLVM to elide np.isnan() checks and breaks evolved missing-value routing.
@njit
def optimize_tree_leaves_jit(
    X, feature_row, threshold_row, left_row, right_row,
    leaf_weight_row, nan_dir_row, target_sums, counts,
    smoothing_row, prior, is_cat_mask, has_categoricals,
    gradients, hessians, lambda_reg, gamma,
    feature_row_2=None, weight_row_1=None, weight_row_2=None,
    sample_weights=None
):
    """
    Evaluates sample traversal through a candidate tree structure, accumulates
    float64 gradient/Hessian sums at terminal leaves, solves w_j* = -G_j / (H_j + lambda),
    and returns reachable-leaf regularized Taylor gain fitness.
    """
    max_nodes = len(feature_row)
    n_samples = X.shape[0]
    has_oblique = feature_row_2 is not None
    has_weights = sample_weights is not None

    G = np.zeros(max_nodes, dtype=np.float64)
    H = np.zeros(max_nodes, dtype=np.float64)
    weight_sum = np.zeros(max_nodes, dtype=np.float64)

    for i in range(n_samples):
        node_idx = 0
        f1 = feature_row[node_idx]
        step = 0

        while f1 != -1 and step < max_nodes:
            val1 = X[i, f1]
            if has_categoricals and is_cat_mask[f1]:
                alpha1 = smoothing_row[node_idx]
                node_val1 = (target_sums[i, f1] + alpha1 * prior) / (counts[i, f1] + alpha1)
            else:
                node_val1 = val1

            # Oblique Linear Combination Check: w1*x1 + w2*x2 >= theta
            if has_oblique and feature_row_2[node_idx] >= 0:
                f2 = feature_row_2[node_idx]
                val2 = X[i, f2]
                if has_categoricals and is_cat_mask[f2]:
                    alpha2 = smoothing_row[node_idx]
                    node_val2 = (target_sums[i, f2] + alpha2 * prior) / (counts[i, f2] + alpha2)
                else:
                    node_val2 = val2

                node_val = weight_row_1[node_idx] * node_val1 + weight_row_2[node_idx] * node_val2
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
            if has_weights:
                sw = np.float64(sample_weights[i])
                G[node_idx] += np.float64(gradients[i]) * sw
                H[node_idx] += np.float64(hessians[i]) * sw
                weight_sum[node_idx] += sw
            else:
                G[node_idx] += np.float64(gradients[i])
                H[node_idx] += np.float64(hessians[i])
                weight_sum[node_idx] += 1.0

    total_gain = 0.0
    reachable_leaves = 0
    lam64 = np.float64(lambda_reg)
    gam64 = np.float64(gamma)

    for j in range(max_nodes):
        leaf_weight_row[j] = np.float32(0.0)

    # BFS from root (slot 0) to count reachable structural leaves T_m
    # and assign closed-form analytical leaf weights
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
            if weight_sum[u] > 0.0:
                denom = H[u] + lam64
                if denom > 1e-12:
                    w_opt = -G[u] / denom
                    leaf_weight_row[u] = np.float32(w_opt)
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

    fitness = total_gain - gam64 * np.float64(reachable_leaves)
    return fitness, reachable_leaves


@njit(parallel=True)
def optimize_population_leaves_jit(
    X, feature_mat, threshold_mat, left_mat, right_mat,
    leaf_weight_mat, nan_dir_mat, target_sums, counts,
    smoothing_mat, prior, is_cat_mask, has_categoricals,
    gradients, hessians, lambda_reg, gamma,
    feature_mat_2=None, weight_mat_1=None, weight_mat_2=None,
    sample_weights=None
):
    """Parallel population-level analytical leaf solver across all candidate chromosomes."""
    n_trees = feature_mat.shape[0]
    fitness_scores = np.zeros(n_trees, dtype=np.float64)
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
            is_cat_mask,
            has_categoricals,
            gradients,
            hessians,
            lambda_reg,
            gamma,
            feature_row_2=f2_row,
            weight_row_1=w1_row,
            weight_row_2=w2_row,
            sample_weights=sample_weights,
        )
        fitness_scores[t_idx] = score

    return fitness_scores


# =====================================================================
# 7. BACKWARD COMPATIBILITY EVALUATOR
# =====================================================================
class BaseFitnessEvaluator(ABC):
    @abstractmethod
    def evaluate(
        self, y_true: np.ndarray, y_pred: np.ndarray,
        leaf_weights: np.ndarray, gamma: float, lambda_reg: float
    ) -> float:
        pass


class RegularizedRMSE(BaseFitnessEvaluator):
    def evaluate(
        self, y_true: np.ndarray, y_pred: np.ndarray,
        leaf_weights: np.ndarray, gamma: float, lambda_reg: float
    ) -> float:
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        active_leaves = leaf_weights[leaf_weights != 0.0]
        n_leaves = len(active_leaves)
        l0_penalty = gamma * n_leaves
        l2_penalty = 0.5 * lambda_reg * np.sum(active_leaves ** 2)
        return -(rmse + l0_penalty + l2_penalty)
