"""
EvoBoost CUDA and Hybrid Computation Engine Module
==================================================

Coordinates parallel decision tree evaluation across 2D CUDA GPU grids
with seamless automatic multi-core Numba CPU fallback. Supports both
Axis-Aligned and Oblique tree chromosomes.
"""

import math
import numpy as np
from numba import njit, prange

try:
    from numba import cuda
    CUDA_AVAILABLE = cuda.is_available()
except Exception:
    CUDA_AVAILABLE = False


# =====================================================================
# 1. 2D GRID CUDA KERNEL (OBLIQUE & AXIS-ALIGNED)
# =====================================================================
if CUDA_AVAILABLE:
    @cuda.jit(fastmath=True)
    def _predict_trees_cuda_kernel(
        X, feature_matrix, threshold_matrix,
        left_child, right_child, leaf_weights, nan_dir,
        target_sums, counts, smoothing_matrix, prior,
        cat_features, out_predictions, tree_offset,
        feature_matrix_2, weight_matrix_1, weight_matrix_2, is_oblique
    ):
        """
        CUDA 2D grid kernel:
        Block/Grid dimensions map along trees (X dimension) and samples (Y dimension).
        Zero global allocation during traversal.
        """
        local_tree_idx, row_idx = cuda.grid(2)
        actual_tree_idx = tree_offset + local_tree_idx

        n_trees = feature_matrix.shape[0]
        n_samples = X.shape[0]
        max_nodes = feature_matrix.shape[1]

        if actual_tree_idx < n_trees and row_idx < n_samples:
            node_idx = 0
            if node_idx < 0 or node_idx >= max_nodes:
                out_predictions[actual_tree_idx, row_idx] = 0.0
                return

            f1 = feature_matrix[actual_tree_idx, node_idx]
            step_count = 0

            while f1 != -1 and step_count < max_nodes:
                if f1 < 0 or f1 >= X.shape[1]:
                    break

                val1 = X[row_idx, f1]
                is_cat1 = False
                for i in range(cat_features.shape[0]):
                    if f1 == cat_features[i]:
                        is_cat1 = True
                        break

                if is_cat1:
                    alpha1 = smoothing_matrix[actual_tree_idx, node_idx]
                    tsum1 = target_sums[row_idx, f1]
                    cnt1 = counts[row_idx, f1]
                    node_val1 = (tsum1 + alpha1 * prior) / (cnt1 + alpha1)
                else:
                    node_val1 = val1

                # Oblique split evaluation
                if is_oblique and feature_matrix_2[actual_tree_idx, node_idx] >= 0:
                    f2 = feature_matrix_2[actual_tree_idx, node_idx]
                    val2 = X[row_idx, f2]
                    is_cat2 = False
                    for i in range(cat_features.shape[0]):
                        if f2 == cat_features[i]:
                            is_cat2 = True
                            break

                    if is_cat2:
                        alpha2 = smoothing_matrix[actual_tree_idx, node_idx]
                        tsum2 = target_sums[row_idx, f2]
                        cnt2 = counts[row_idx, f2]
                        node_val2 = (tsum2 + alpha2 * prior) / (cnt2 + alpha2)
                    else:
                        node_val2 = val2

                    w1 = weight_matrix_1[actual_tree_idx, node_idx]
                    w2 = weight_matrix_2[actual_tree_idx, node_idx]
                    node_val = w1 * node_val1 + w2 * node_val2
                else:
                    if is_oblique:
                        node_val = weight_matrix_1[actual_tree_idx, node_idx] * node_val1
                    else:
                        node_val = node_val1

                if math.isnan(node_val):
                    go_right = nan_dir[actual_tree_idx, node_idx] == 1
                else:
                    go_right = node_val >= threshold_matrix[actual_tree_idx, node_idx]

                if go_right:
                    node_idx = right_child[actual_tree_idx, node_idx]
                else:
                    node_idx = left_child[actual_tree_idx, node_idx]

                if node_idx < 0 or node_idx >= max_nodes:
                    break

                f1 = feature_matrix[actual_tree_idx, node_idx]
                step_count += 1

            if 0 <= node_idx < max_nodes:
                out_predictions[actual_tree_idx, row_idx] = leaf_weights[actual_tree_idx, node_idx]
            else:
                out_predictions[actual_tree_idx, row_idx] = 0.0


# =====================================================================
# 2. MULTI-CORE NUMBA CPU PARALLEL FALLBACK
# =====================================================================
@njit(parallel=True, fastmath=True)
def _predict_trees_cpu_parallel(
    X, feature_matrix, threshold_matrix,
    left_child, right_child, leaf_weights, nan_dir,
    target_sums, counts, smoothing_matrix, prior,
    cat_features, out_predictions,
    feature_matrix_2=None, weight_matrix_1=None, weight_matrix_2=None, is_oblique=False
):
    """
    Evaluates population of trees in parallel across CPU cores using OpenMP/prange.
    """
    n_trees = feature_matrix.shape[0]
    n_samples = X.shape[0]
    max_nodes = feature_matrix.shape[1]

    for tree_idx in prange(n_trees):
        for row_idx in range(n_samples):
            node_idx = 0
            f1 = feature_matrix[tree_idx, node_idx]
            step_count = 0

            while f1 != -1 and step_count < max_nodes:
                if f1 < 0 or f1 >= X.shape[1]:
                    break

                val1 = X[row_idx, f1]
                is_cat1 = False
                for c_idx in range(cat_features.shape[0]):
                    if f1 == cat_features[c_idx]:
                        is_cat1 = True
                        break

                if is_cat1:
                    alpha1 = smoothing_matrix[tree_idx, node_idx]
                    tsum1 = target_sums[row_idx, f1]
                    cnt1 = counts[row_idx, f1]
                    node_val1 = (tsum1 + alpha1 * prior) / (cnt1 + alpha1)
                else:
                    node_val1 = val1

                if is_oblique and feature_matrix_2 is not None and feature_matrix_2[tree_idx, node_idx] >= 0:
                    f2 = feature_matrix_2[tree_idx, node_idx]
                    val2 = X[row_idx, f2]
                    is_cat2 = False
                    for c_idx in range(cat_features.shape[0]):
                        if f2 == cat_features[c_idx]:
                            is_cat2 = True
                            break

                    if is_cat2:
                        alpha2 = smoothing_matrix[tree_idx, node_idx]
                        tsum2 = target_sums[row_idx, f2]
                        cnt2 = counts[row_idx, f2]
                        node_val2 = (tsum2 + alpha2 * prior) / (cnt2 + alpha2)
                    else:
                        node_val2 = val2

                    w1 = weight_matrix_1[tree_idx, node_idx]
                    w2 = weight_matrix_2[tree_idx, node_idx]
                    node_val = w1 * node_val1 + w2 * node_val2
                else:
                    if is_oblique and weight_matrix_1 is not None:
                        node_val = weight_matrix_1[tree_idx, node_idx] * node_val1
                    else:
                        node_val = node_val1

                if np.isnan(node_val):
                    go_right = nan_dir[tree_idx, node_idx] == 1
                else:
                    go_right = node_val >= threshold_matrix[tree_idx, node_idx]

                if go_right:
                    node_idx = right_child[tree_idx, node_idx]
                else:
                    node_idx = left_child[tree_idx, node_idx]

                if node_idx < 0 or node_idx >= max_nodes:
                    break

                f1 = feature_matrix[tree_idx, node_idx]
                step_count += 1

            if 0 <= node_idx < max_nodes:
                out_predictions[tree_idx, row_idx] = leaf_weights[tree_idx, node_idx]
            else:
                out_predictions[tree_idx, row_idx] = 0.0


# =====================================================================
# 3. COMPUTATION ENGINE MANAGER
# =====================================================================
class EvoCudaEngine:
    """
    Manages memory transfers, GPU device arrays, and kernel launches.
    Gracefully falls back to multi-threaded CPU execution when CUDA is unavailable.
    """
    def __init__(self, X_enc, target_sums, counts, prior, cat_features_arr, use_cuda=True):
        self.use_cuda = use_cuda and CUDA_AVAILABLE
        self.prior = np.float32(prior)
        self.n_samples = X_enc.shape[0]
        self.n_features = X_enc.shape[1]

        self.X_enc = np.ascontiguousarray(X_enc, dtype=np.float32)
        self.target_sums = np.ascontiguousarray(target_sums, dtype=np.float32)
        self.counts = np.ascontiguousarray(counts, dtype=np.int32)
        self.cat_features_arr = np.ascontiguousarray(cat_features_arr, dtype=np.int32)
        self.is_allocated = False

        if self.use_cuda:
            self.d_X = cuda.to_device(self.X_enc)
            self.d_target_sums = cuda.to_device(self.target_sums)
            self.d_counts = cuda.to_device(self.counts)
            self.d_cat_features = cuda.to_device(self.cat_features_arr)
        else:
            self.d_X = self.X_enc
            self.d_target_sums = self.target_sums
            self.d_counts = self.counts
            self.d_cat_features = self.cat_features_arr

    def predict_population(self, matrices, batch_size=100) -> np.ndarray:
        """
        Evaluates predictions for all trees in the current population.
        """
        n_estimators = matrices['feature_matrix'].shape[0]
        is_oblique = 'feature_matrix_2' in matrices

        if self.use_cuda:
            if not self.is_allocated:
                self.d_feature = cuda.device_array_like(matrices['feature_matrix'])
                self.d_threshold = cuda.device_array_like(matrices['threshold_matrix'])
                self.d_left = cuda.device_array_like(matrices['left_child_matrix'])
                self.d_right = cuda.device_array_like(matrices['right_child_matrix'])
                self.d_weight = cuda.device_array_like(matrices['leaf_weight_matrix'])
                self.d_nan = cuda.device_array_like(matrices['nan_direction_matrix'])
                self.d_smooth = cuda.device_array_like(matrices['smoothing_matrix'])
                if is_oblique:
                    self.d_f2 = cuda.device_array_like(matrices['feature_matrix_2'])
                    self.d_w1 = cuda.device_array_like(matrices['weight_matrix_1'])
                    self.d_w2 = cuda.device_array_like(matrices['weight_matrix_2'])
                else:
                    self.d_f2 = cuda.device_array((1, 1), dtype=np.int16)
                    self.d_w1 = cuda.device_array((1, 1), dtype=np.float32)
                    self.d_w2 = cuda.device_array((1, 1), dtype=np.float32)

                self.d_predictions = cuda.device_array((n_estimators, self.n_samples), dtype=np.float32)
                self.is_allocated = True

            self.d_feature.copy_to_device(np.ascontiguousarray(matrices['feature_matrix']))
            self.d_threshold.copy_to_device(np.ascontiguousarray(matrices['threshold_matrix']))
            self.d_left.copy_to_device(np.ascontiguousarray(matrices['left_child_matrix']))
            self.d_right.copy_to_device(np.ascontiguousarray(matrices['right_child_matrix']))
            self.d_weight.copy_to_device(np.ascontiguousarray(matrices['leaf_weight_matrix']))
            self.d_nan.copy_to_device(np.ascontiguousarray(matrices['nan_direction_matrix']))
            self.d_smooth.copy_to_device(np.ascontiguousarray(matrices['smoothing_matrix']))
            if is_oblique:
                self.d_f2.copy_to_device(np.ascontiguousarray(matrices['feature_matrix_2']))
                self.d_w1.copy_to_device(np.ascontiguousarray(matrices['weight_matrix_1']))
                self.d_w2.copy_to_device(np.ascontiguousarray(matrices['weight_matrix_2']))

            threads_per_block = (16, 16)
            for tree_offset in range(0, n_estimators, batch_size):
                current_batch_size = min(batch_size, n_estimators - tree_offset)
                blocks_x = math.ceil(current_batch_size / threads_per_block[0])
                blocks_y = math.ceil(self.n_samples / threads_per_block[1])
                blocks_per_grid = (blocks_x, blocks_y)

                _predict_trees_cuda_kernel[blocks_per_grid, threads_per_block](
                    self.d_X, self.d_feature, self.d_threshold,
                    self.d_left, self.d_right, self.d_weight, self.d_nan,
                    self.d_target_sums, self.d_counts, self.d_smooth,
                    self.prior, self.d_cat_features, self.d_predictions,
                    tree_offset, self.d_f2, self.d_w1, self.d_w2, is_oblique
                )
                cuda.synchronize()

            return self.d_predictions.copy_to_host()

        else:
            out_predictions = np.zeros((n_estimators, self.n_samples), dtype=np.float32)
            f2 = matrices['feature_matrix_2'] if is_oblique else None
            w1 = matrices['weight_matrix_1'] if is_oblique else None
            w2 = matrices['weight_matrix_2'] if is_oblique else None

            _predict_trees_cpu_parallel(
                self.X_enc,
                matrices['feature_matrix'],
                matrices['threshold_matrix'],
                matrices['left_child_matrix'],
                matrices['right_child_matrix'],
                matrices['leaf_weight_matrix'],
                matrices['nan_direction_matrix'],
                self.target_sums,
                self.counts,
                matrices['smoothing_matrix'],
                self.prior,
                self.cat_features_arr,
                out_predictions,
                feature_matrix_2=f2,
                weight_matrix_1=w1,
                weight_matrix_2=w2,
                is_oblique=is_oblique
            )
            return out_predictions