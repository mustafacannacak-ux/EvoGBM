"""
Loss functions and the leaf solver.

Each loss returns first and second derivatives with respect to the raw
prediction. Available losses: squared error, binary log-loss, softmax
cross-entropy, and a wrapper for user-supplied ``(grad, hess)`` callables.
The leaf solver computes ``-G / (H + lambda)`` per leaf and the regularised
fitness used to rank candidate trees.
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional, Tuple

import numpy as np
from numba import njit, prange

from ._jit import cached_njit


# Loss interface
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


# Squared error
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


# Binary log-loss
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


# Softmax cross-entropy (3+ classes)
class SoftmaxCrossEntropyLoss(BaseLoss):
    """Multi-class cross-entropy loss with numerically stable Softmax link.

    Uses the standard diagonal upper-bound Hessian
    `max(2 * p * (1 - p), 1e-4)` per class channel.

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


# User-defined objectives
class CustomObjectiveLoss(BaseLoss):
    """Adapter wrapping a user-supplied differentiable objective callable.

    Parameters
    ----------
    custom_fn : callable
        Function with signature `custom_fn(y_true, y_raw) -> (grad, hess)`.
    loss_fn : callable or None, default=None
        Optional scalar evaluation function `loss_fn(y_true, y_raw) -> float`.
    base_loss : BaseLoss or None, default=None
        Supplies the link function and, when `loss_fn` is omitted, the
        reported loss. Defaults to `SquaredErrorLoss` (identity link); the
        classifier passes `BinaryCrossEntropyLoss` so that raw margins are
        mapped to probabilities.
    """

    def __init__(
        self,
        custom_fn: Callable,
        loss_fn: Optional[Callable] = None,
        base_loss: Optional[BaseLoss] = None,
    ):
        self.custom_fn = custom_fn
        self.loss_fn = loss_fn
        self.base_loss = base_loss if base_loss is not None else SquaredErrorLoss()

    def loss(
        self, y_true: np.ndarray, y_raw: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> float:
        if self.loss_fn is not None:
            return float(self.loss_fn(y_true, y_raw))
        return self.base_loss.loss(y_true, y_raw, sample_weight=sample_weight)

    def gradient(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        return self.grad_hess(y_true, y_raw)[0]

    def hessian(self, y_true: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        return self.grad_hess(y_true, y_raw)[1]

    def grad_hess(self, y_true: np.ndarray, y_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        grad, hess = self.custom_fn(y_true, y_raw)
        grad = np.asarray(grad, dtype=np.float32)
        hess = np.asarray(hess, dtype=np.float32)
        # The kernels index these arrays without bounds checks.
        if grad.shape != y_raw.shape or hess.shape != y_raw.shape:
            raise ValueError(
                f"Custom objective must return grad and hess of shape {y_raw.shape}, "
                f"got {grad.shape} and {hess.shape}."
            )
        return grad, hess

    def transform_raw(self, y_raw: np.ndarray) -> np.ndarray:
        return self.base_loss.transform_raw(y_raw)


# Leaf solver
# Don't enable fastmath here: -ffinite-math-only lets
# LLVM drop np.isnan() checks, which breaks NaN routing.
#
# optimize_tree_leaves_jit is the plain row-by-row version. Training uses
# evaluate_population_jit below; the test suite checks that both agree exactly.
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

            # Oblique split: w1*x1 + w2*x2 >= theta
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

    # BFS from the root to count reachable leaves (T_m)
    # and set their closed-form weights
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


# Rows handled at a time. Small enough for the scratch buffers and the feature
# columns of a tree to stay in L1/L2, large enough to amortise the per-node setup.
_BLOCK_ROWS = 1024


@cached_njit(error_model="numpy")
def _load_feature(X_cols, cat_slot, target_sums, counts, prior, feature, alpha, start, stop, out):
    """Write one (smoothed, if categorical) feature for rows start:stop into out."""
    slot = cat_slot[feature]
    if slot < 0:
        col = X_cols[feature, start:stop]
        for b in range(len(col)):
            out[b] = col[b]
    else:
        sums = target_sums[slot, start:stop]
        cnts = counts[slot, start:stop]
        for b in range(len(sums)):
            out[b] = (sums[b] + alpha * prior) / (cnts[b] + np.float64(alpha))


@cached_njit(error_model="numpy")
def _route_block(node, value, k, left, right, threshold, nan_right):
    """Move the rows sitting at node k to a child. Branch-free, so LLVM vectorises it.

    Comparisons with NaN are false: `value >= t` sends NaN left and
    `not (value < t)` sends it right, which is all the NaN handling needed.
    """
    if nan_right:
        for b in range(len(value)):
            current = node[b]
            node[b] = (left if value[b] < threshold else right) if current == k else current
    else:
        for b in range(len(value)):
            current = node[b]
            node[b] = (right if value[b] >= threshold else left) if current == k else current


@cached_njit(parallel=True)
def take_rows_jit(columns, rows):
    """`columns[:, rows]` in C order: NumPy returns that copy Fortran-ordered, and the
    search kernel, which reads one feature at a time, is several times slower on it."""
    out = np.empty((columns.shape[0], len(rows)), dtype=columns.dtype)
    for f in prange(columns.shape[0]):
        for i in range(len(rows)):
            out[f, i] = columns[f, rows[i]]
    return out


@cached_njit(parallel=True, error_model="numpy")
def evaluate_population_jit(
    X_cols, cat_slot, target_sums, counts, prior,
    feature_mat, feature_mat_2, weight_mat_1, weight_mat_2, threshold_mat,
    left_mat, right_mat, nan_dir_mat, smoothing_mat, leaf_weight_mat,
    gradients, hessians, sample_weights, lambda_reg, gamma,
    first_tree, fitness
):
    """Solve the leaf weights and the fitness of trees first_tree, first_tree + 1, ...

    `X_cols` is the feature matrix stored one feature per row, and
    `target_sums` / `counts` hold one row per categorical feature
    (`cat_slot[f]` is that row, or -1 for numeric features). An empty
    `sample_weights` means unweighted. Results go to `leaf_weight_mat` and
    `fitness`.

    Rows are processed in blocks and routed one tree node at a time instead of
    walking each row down the tree. Every leaf still receives its rows in their
    original order, so the float64 sums are bit-identical to
    `optimize_tree_leaves_jit`.
    """
    n_trees, max_nodes = feature_mat.shape
    n_samples = X_cols.shape[1]
    has_weights = len(sample_weights) > 0
    lam = np.float64(lambda_reg)

    for t in prange(first_tree, n_trees):
        # Breadth-first list of reachable nodes
        internal = np.empty(max_nodes, dtype=np.int32)
        leaves = np.empty(max_nodes, dtype=np.int32)
        queue = np.empty(max_nodes, dtype=np.int32)
        n_internal = 0
        n_leaves = 0
        head = 0
        tail = 1
        queue[0] = 0
        valid = True
        while head < tail:
            u = queue[head]
            head += 1
            if feature_mat[t, u] == -1:
                leaves[n_leaves] = u
                n_leaves += 1
                continue
            left = left_mat[t, u]
            right = right_mat[t, u]
            if left < 0 or right < 0 or left >= max_nodes or right >= max_nodes or tail + 2 > max_nodes:
                valid = False  # malformed tree, only possible with user-written operators
                break
            internal[n_internal] = u
            n_internal += 1
            queue[tail] = left
            queue[tail + 1] = right
            tail += 2

        for j in range(max_nodes):
            leaf_weight_mat[t, j] = np.float32(0.0)
        if not valid:
            fitness[t] = -np.inf
            continue

        G = np.zeros(max_nodes, dtype=np.float64)
        H = np.zeros(max_nodes, dtype=np.float64)
        occupied = np.zeros(max_nodes, dtype=np.bool_)
        node_buf = np.empty(_BLOCK_ROWS, dtype=np.int32)
        value_buf = np.empty(_BLOCK_ROWS, dtype=np.float64)
        value_buf_2 = np.empty(_BLOCK_ROWS, dtype=np.float64)

        for start in range(0, n_samples, _BLOCK_ROWS):
            stop = min(n_samples, start + _BLOCK_ROWS)
            size = stop - start
            node = node_buf[:size]
            value = value_buf[:size]
            for b in range(size):
                node[b] = 0

            for z in range(n_internal):
                k = internal[z]
                f1 = feature_mat[t, k]
                f2 = feature_mat_2[t, k]
                alpha = smoothing_mat[t, k]
                if f2 >= 0:
                    w1 = np.float64(weight_mat_1[t, k])
                    w2 = np.float64(weight_mat_2[t, k])
                    if cat_slot[f1] < 0 and cat_slot[f2] < 0:
                        col_1 = X_cols[f1, start:stop]
                        col_2 = X_cols[f2, start:stop]
                        for b in range(size):
                            value[b] = w1 * col_1[b] + w2 * col_2[b]
                    else:
                        value_2 = value_buf_2[:size]
                        _load_feature(X_cols, cat_slot, target_sums, counts, prior, f1, alpha, start, stop, value)
                        _load_feature(X_cols, cat_slot, target_sums, counts, prior, f2, alpha, start, stop, value_2)
                        for b in range(size):
                            value[b] = w1 * value[b] + w2 * value_2[b]
                else:
                    _load_feature(X_cols, cat_slot, target_sums, counts, prior, f1, alpha, start, stop, value)

                _route_block(
                    node, value, k, np.int32(left_mat[t, k]), np.int32(right_mat[t, k]),
                    np.float64(threshold_mat[t, k]), nan_dir_mat[t, k] == 1,
                )

            if has_weights:
                for b in range(size):
                    j = node[b]
                    w = sample_weights[start + b]
                    G[j] += np.float64(gradients[start + b]) * w
                    H[j] += np.float64(hessians[start + b]) * w
                    if w > 0.0:
                        occupied[j] = True
            else:
                for b in range(size):
                    j = node[b]
                    G[j] += np.float64(gradients[start + b])
                    H[j] += np.float64(hessians[start + b])
                    occupied[j] = True

        gain = 0.0
        for z in range(n_leaves):
            j = leaves[z]
            if occupied[j]:
                denom = H[j] + lam
                if denom > 1e-12:
                    leaf_weight_mat[t, j] = np.float32(-G[j] / denom)
                    gain += 0.5 * (G[j] * G[j]) / denom
        fitness[t] = gain - np.float64(gamma) * np.float64(n_leaves)
