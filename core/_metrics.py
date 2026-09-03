"""
EvoBoost Objective Functions and Newton-Raphson Leaf Solver Module
==================================================================

Provides first and second-order loss derivatives (Gradients - g, Hessians - h),
regularized gain evaluations, and analytic leaf weight optimization supporting
both axis-aligned and oblique decision trees.
"""

import numpy as np
from numba import njit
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
        """Transforms raw margin values into calibrated predictions (e.g., sigmoid)."""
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
# 3. BINARY CROSS-ENTROPY LOSS (LOG-LOSS FOR CLASSIFICATION)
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
# 4. ANALYTIC NEWTON-RAPHSON LEAF SOLVER (OBLIQUE & AXIS-ALIGNED)
# =====================================================================
@njit(fastmath=True)
def optimize_tree_leaves_jit(
    X, feature_row, threshold_row, left_row, right_row,
    leaf_weight_row, nan_dir_row, target_sums, counts,
    smoothing_row, prior, cat_features,
    gradients, hessians, lambda_reg, gamma,
    feature_row_2=None, weight_row_1=None, weight_row_2=None
):
    """
    Evaluates sample traversal through a given tree structure (Oblique or Axis-Aligned),
    accumulates gradient statistics at active leaves, analytically solves optimal
    leaf weights w* = -G / (H + lambda) via 2nd-order Taylor expansion,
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
                if has_oblique and weight_row_1 is not None:
                    node_val = weight_row_1[node_idx] * node_val1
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
            G[node_idx] += gradients[i]
            H[node_idx] += hessians[i]
            sample_count[node_idx] += 1

    total_gain = 0.0
    active_leaves = 0

    # Solve optimal leaf weights analytically: w* = -G / (H + lambda)
    for j in range(max_nodes):
        if feature_row[j] == -1 and sample_count[j] > 0:
            active_leaves += 1
            denom = H[j] + lambda_reg
            w_opt = -G[j] / denom
            leaf_weight_row[j] = w_opt
            total_gain += 0.5 * (G[j] * G[j]) / denom

    fitness = total_gain - gamma * active_leaves
    return fitness, active_leaves


# =====================================================================
# 5. BACKWARD COMPATIBILITY EVALUATOR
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
