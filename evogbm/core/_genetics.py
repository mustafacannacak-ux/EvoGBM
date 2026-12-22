"""
EvoGBM Genetic Operators and Oblique Tree Chromosome Module
=============================================================

Implements Structure of Arrays (SoA) genetic representations, specialized
mutation and crossover operators, fused Numba JIT evolutionary kernels, and
parallel ensemble prediction supporting both Axis-Aligned and Bivariate Oblique
decision trees.

NOTE: fastmath=True is intentionally avoided in traversal kernels so LLVM never
optimizes away np.isnan() missing-value checks.
"""

from abc import ABC, abstractmethod
from typing import Dict
import numpy as np
from numba import njit, prange


# =====================================================================
# 0. DETERMINISTIC NUMBA RNG SEEDING
# =====================================================================
@njit
def seed_numba_rng(seed: int) -> None:
    """Seeds Numba's thread-local / module C-PRNG for deterministic execution."""
    np.random.seed(seed)


# =====================================================================
# 1. NUMBA CPU PREDICTION ENGINES (SINGLE TREE & PACKED ENSEMBLE)
# =====================================================================
@njit(parallel=True)
def predict_tree_cpu(
    X, tree_idx,
    feature_matrix, threshold_matrix,
    left_child, right_child, leaf_weights, nan_dir,
    target_sums, counts, smoothing_matrix, prior, categorical_features,
    feature_matrix_2=None, weight_matrix_1=None, weight_matrix_2=None
):
    """
    Multi-core parallel CPU single-tree prediction engine (kept for compatibility).
    """
    n_samples = X.shape[0]
    predictions = np.zeros(n_samples, dtype=np.float32)
    max_nodes = feature_matrix.shape[1]
    has_oblique = feature_matrix_2 is not None
    n_cats = len(categorical_features)

    for i in prange(n_samples):
        node_idx = 0
        f1 = feature_matrix[tree_idx, node_idx]
        step_count = 0

        while f1 != -1 and step_count < max_nodes:
            if f1 < 0 or f1 >= X.shape[1]:
                break

            val1 = X[i, f1]
            is_cat1 = False
            for c in range(n_cats):
                if f1 == categorical_features[c]:
                    is_cat1 = True
                    break

            if is_cat1:
                alpha1 = smoothing_matrix[tree_idx, node_idx]
                node_val1 = (target_sums[i, f1] + alpha1 * prior) / (counts[i, f1] + alpha1)
            else:
                node_val1 = val1

            if has_oblique and feature_matrix_2[tree_idx, node_idx] >= 0:
                f2 = feature_matrix_2[tree_idx, node_idx]
                val2 = X[i, f2]
                is_cat2 = False
                for c in range(n_cats):
                    if f2 == categorical_features[c]:
                        is_cat2 = True
                        break

                if is_cat2:
                    alpha2 = smoothing_matrix[tree_idx, node_idx]
                    node_val2 = (target_sums[i, f2] + alpha2 * prior) / (counts[i, f2] + alpha2)
                else:
                    node_val2 = val2

                w1 = weight_matrix_1[tree_idx, node_idx]
                w2 = weight_matrix_2[tree_idx, node_idx]
                node_value = w1 * node_val1 + w2 * node_val2
            else:
                node_value = node_val1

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
            predictions[i] = np.float32(0.0)

    return predictions


@njit(parallel=True)
def _predict_ensemble_cpu_jit(
    X, f1_mat, thresh_mat, lc_mat, rc_mat, lw_mat, nan_mat, smooth_mat,
    f2_mat, w1_mat, w2_mat, tree_mults, tree_classes,
    base_preds, learning_rate_unused, is_multiclass, n_classes,
    target_sums, counts, prior, is_cat_mask, has_categoricals, is_oblique
):
    """
    Packed single-dispatch parallel CPU ensemble predictor across all M trees
    and all samples in a single Numba invocation (supports 3D channel-aware target_sums).
    Returns (n_samples, n_classes) if is_multiclass else (n_samples, 1).
    """
    n_samples = X.shape[0]
    n_features = X.shape[1]
    n_trees = f1_mat.shape[0]
    max_nodes = f1_mat.shape[1]
    n_ts_channels = target_sums.shape[0]
    out_cols = n_classes if is_multiclass else 1
    out = np.empty((n_samples, out_cols), dtype=np.float32)

    for i in prange(n_samples):
        for c in range(out_cols):
            out[i, c] = base_preds[c]

        for t_idx in range(n_trees):
            ch = tree_classes[t_idx] if is_multiclass else 0
            ts_ch = ch if (is_multiclass and n_ts_channels > 1) else 0
            node_idx = 0
            f1 = f1_mat[t_idx, node_idx]
            step = 0

            while f1 != -1 and step < max_nodes:
                if f1 < 0 or f1 >= n_features:
                    break

                if has_categoricals and is_cat_mask[f1]:
                    alpha1 = smooth_mat[t_idx, node_idx]
                    node_val1 = (target_sums[ts_ch, i, f1] + alpha1 * prior) / (counts[i, f1] + alpha1)
                else:
                    node_val1 = X[i, f1]

                if is_oblique and f2_mat[t_idx, node_idx] >= 0:
                    f2 = f2_mat[t_idx, node_idx]
                    if has_categoricals and is_cat_mask[f2]:
                        alpha2 = smooth_mat[t_idx, node_idx]
                        node_val2 = (target_sums[ts_ch, i, f2] + alpha2 * prior) / (counts[i, f2] + alpha2)
                    else:
                        node_val2 = X[i, f2]
                    node_val = w1_mat[t_idx, node_idx] * node_val1 + w2_mat[t_idx, node_idx] * node_val2
                else:
                    node_val = node_val1

                if np.isnan(node_val):
                    go_right = nan_mat[t_idx, node_idx] == 1
                else:
                    go_right = node_val >= thresh_mat[t_idx, node_idx]

                if go_right:
                    node_idx = rc_mat[t_idx, node_idx]
                else:
                    node_idx = lc_mat[t_idx, node_idx]

                if node_idx < 0 or node_idx >= max_nodes:
                    break

                f1 = f1_mat[t_idx, node_idx]
                step += 1

            if 0 <= node_idx < max_nodes:
                out[i, ch] += tree_mults[t_idx] * lw_mat[t_idx, node_idx]

    return out


def predict_ensemble_cpu(
    X, f1_mat, thresh_mat, lc_mat, rc_mat, lw_mat, nan_mat, smooth_mat,
    f2_mat, w1_mat, w2_mat, tree_mults, tree_classes,
    base_preds, learning_rate_unused, is_multiclass, n_classes,
    target_sums, counts, prior, is_cat_mask, has_categoricals, is_oblique
):
    """
    Wrapper dispatching 2D or 3D channel-aware target_sums into the Numba ensemble kernel.
    """
    ts_3d = target_sums[np.newaxis, :, :] if target_sums.ndim == 2 else target_sums
    return _predict_ensemble_cpu_jit(
        X, f1_mat, thresh_mat, lc_mat, rc_mat, lw_mat, nan_mat, smooth_mat,
        f2_mat, w1_mat, w2_mat, tree_mults, tree_classes,
        base_preds, learning_rate_unused, is_multiclass, n_classes,
        ts_3d, counts, prior, is_cat_mask, has_categoricals, is_oblique
    )


# =====================================================================
# 2. FUSED POPULATION INITIALIZATION & EVOLUTION KERNELS (NUMBA JIT)
# =====================================================================
@njit
def jit_init_population(
    f1_mat, thresh_mat, lc_mat, rc_mat, lw_mat, nan_mat, smooth_mat,
    f2_mat, w1_mat, w2_mat, is_oblique, feature_indices,
    smooth_min=0.5, smooth_max=8.0
):
    """
    Fused Numba JIT initializer for mixed-depth SoA oblique chromosomes.
    Dynamically diversifies D_init across {1, ..., D_max} supported by max_nodes.
    """
    n_pop, max_nodes = f1_mat.shape
    n_feats = len(feature_indices)

    # Determine max binary depth D_max supported cleanly by max_nodes
    max_init_depth = 1
    while (1 << (max_init_depth + 1)) < max_nodes:
        max_init_depth += 1

    for i in range(n_pop):
        d_init = (i % max_init_depth) + 1
        n_internal = (1 << d_init) - 1

        for j in range(max_nodes):
            f1_mat[i, j] = np.int16(-1)
            thresh_mat[i, j] = np.float32(np.random.normal(0.0, 0.75))
            lc_mat[i, j] = np.int16(-1)
            rc_mat[i, j] = np.int16(-1)
            lw_mat[i, j] = np.float32(0.0)
            nan_mat[i, j] = np.int8(np.random.randint(0, 2))
            if smooth_min >= smooth_max:
                smooth_mat[i, j] = np.float32(smooth_min)
            else:
                smooth_mat[i, j] = np.float32(np.random.uniform(smooth_min, smooth_max))
            if is_oblique:
                f2_mat[i, j] = np.int16(-1)
                w1_mat[i, j] = np.float32(1.0)
                w2_mat[i, j] = np.float32(0.0)

        for k in range(n_internal):
            left_c = 2 * k + 1
            right_c = 2 * k + 2
            if right_c >= max_nodes:
                break

            f1_idx = np.random.randint(0, n_feats)
            f1_val = np.int16(feature_indices[f1_idx])
            f1_mat[i, k] = f1_val
            lc_mat[i, k] = np.int16(left_c)
            rc_mat[i, k] = np.int16(right_c)

            if is_oblique and n_feats >= 2 and np.random.rand() < 0.80:
                f2_idx = np.random.randint(0, n_feats)
                if f2_idx == f1_idx:
                    f2_idx = (f1_idx + 1) % n_feats
                f2_val = np.int16(feature_indices[f2_idx])
                phi = np.random.uniform(-np.pi, np.pi)
                f2_mat[i, k] = f2_val
                w1_mat[i, k] = np.float32(np.cos(phi))
                w2_mat[i, k] = np.float32(np.sin(phi))


@njit
def jit_evolve_generation(
    dst_f1, dst_thresh, dst_lc, dst_rc, dst_lw, dst_nan, dst_smooth,
    dst_f2, dst_w1, dst_w2,
    src_f1, src_thresh, src_lc, src_rc, src_lw, src_nan, src_smooth,
    src_f2, src_w1, src_w2,
    fitness_scores, ranked_indices, n_elite, tournament_size,
    is_oblique, has_categoricals, feature_indices,
    mut_rate, thresh_scale, weight_scale, smooth_scale,
    prune_prob=0.5, smooth_min=0.5, smooth_max=8.0
):
    """
    Fused serial Numba JIT evolutionary step (deterministic under seed_numba_rng):
    1. Elitism preservation.
    2. k_tour tournament parent selection & BFS binary subtree crossover.
    3. All 6 domain-specific continuous, angular, subspace, NaN, smoothing,
       and bidirectional split/prune structural mutations in one compiled call.
    """
    n_pop, max_nodes = dst_f1.shape
    n_pool = len(feature_indices)
    max_internal = max(1, max_nodes // 2)

    # Scratch BFS buffers reused across offspring
    cx_queue = np.empty(max_nodes, dtype=np.int32)
    bfs_q = np.empty(max_nodes, dtype=np.int32)
    prune_list = np.empty(max_nodes, dtype=np.int32)
    split_list = np.empty(max_nodes, dtype=np.int32)

    # 1. Preserve elites unchanged
    for idx in range(n_elite):
        e_src = ranked_indices[idx]
        for j in range(max_nodes):
            dst_f1[idx, j] = src_f1[e_src, j]
            dst_thresh[idx, j] = src_thresh[e_src, j]
            dst_lc[idx, j] = src_lc[e_src, j]
            dst_rc[idx, j] = src_rc[e_src, j]
            dst_lw[idx, j] = src_lw[e_src, j]
            dst_nan[idx, j] = src_nan[e_src, j]
            dst_smooth[idx, j] = src_smooth[e_src, j]
            if is_oblique:
                dst_f2[idx, j] = src_f2[e_src, j]
                dst_w1[idx, j] = src_w1[e_src, j]
                dst_w2[idx, j] = src_w2[e_src, j]

    # 2. Generate offspring via tournament selection, subtree crossover & mutations
    for target_idx in range(n_elite, n_pop):
        # Parent 1 tournament
        p1 = np.random.randint(0, n_pop)
        best_val1 = fitness_scores[p1]
        for _ in range(1, tournament_size):
            cand = np.random.randint(0, n_pop)
            if fitness_scores[cand] > best_val1:
                best_val1 = fitness_scores[cand]
                p1 = cand

        # Parent 2 tournament
        p2 = np.random.randint(0, n_pop)
        best_val2 = fitness_scores[p2]
        for _ in range(1, tournament_size):
            cand = np.random.randint(0, n_pop)
            if fitness_scores[cand] > best_val2:
                best_val2 = fitness_scores[cand]
                p2 = cand

        # Copy Parent 1 base chromosome
        for j in range(max_nodes):
            dst_f1[target_idx, j] = src_f1[p1, j]
            dst_thresh[target_idx, j] = src_thresh[p1, j]
            dst_lc[target_idx, j] = src_lc[p1, j]
            dst_rc[target_idx, j] = src_rc[p1, j]
            dst_lw[target_idx, j] = src_lw[p1, j]
            dst_nan[target_idx, j] = src_nan[p1, j]
            dst_smooth[target_idx, j] = src_smooth[p1, j]
            if is_oblique:
                dst_f2[target_idx, j] = src_f2[p1, j]
                dst_w1[target_idx, j] = src_w1[p1, j]
                dst_w2[target_idx, j] = src_w2[p1, j]

        # Binary Subtree Crossover (swap k_cross and descendants 2u+1, 2u+2)
        if p1 != p2 and max_internal > 1:
            k_cross = np.random.randint(1, max_internal)
            head = 0
            tail = 0
            cx_queue[tail] = k_cross
            tail += 1
            while head < tail:
                u = cx_queue[head]
                head += 1
                dst_f1[target_idx, u] = src_f1[p2, u]
                dst_thresh[target_idx, u] = src_thresh[p2, u]
                dst_lc[target_idx, u] = src_lc[p2, u]
                dst_rc[target_idx, u] = src_rc[p2, u]
                dst_lw[target_idx, u] = src_lw[p2, u]
                dst_nan[target_idx, u] = src_nan[p2, u]
                dst_smooth[target_idx, u] = src_smooth[p2, u]
                if is_oblique:
                    dst_f2[target_idx, u] = src_f2[p2, u]
                    dst_w1[target_idx, u] = src_w1[p2, u]
                    dst_w2[target_idx, u] = src_w2[p2, u]
                left_c = 2 * u + 1
                right_c = 2 * u + 2
                if left_c < max_nodes and tail < max_nodes:
                    cx_queue[tail] = left_c
                    tail += 1
                if right_c < max_nodes and tail < max_nodes:
                    cx_queue[tail] = right_c
                    tail += 1

        # Threshold Gaussian Mutation + NaN Bit Flip Mutation + Feature/Oblique Toggle + Smoothing
        for j in range(max_nodes):
            if np.random.rand() < mut_rate:
                dst_thresh[target_idx, j] += np.float32(np.random.normal(0.0, thresh_scale))

            if np.random.rand() < mut_rate:
                dst_nan[target_idx, j] = np.int8(1 - dst_nan[target_idx, j])

            if has_categoricals and dst_f1[target_idx, j] != -1:
                if smooth_min >= smooth_max:
                    dst_smooth[target_idx, j] = np.float32(smooth_min)
                elif np.random.rand() < mut_rate:
                    s_new = float(dst_smooth[target_idx, j]) + np.random.normal(0.0, smooth_scale)
                    if s_new < smooth_min:
                        s_new = smooth_min
                    elif s_new > smooth_max:
                        s_new = smooth_max
                    dst_smooth[target_idx, j] = np.float32(s_new)

            if dst_f1[target_idx, j] != -1 and np.random.rand() < mut_rate:
                if (not is_oblique) or n_pool < 2:
                    dst_f1[target_idx, j] = np.int16(feature_indices[np.random.randint(0, n_pool)])
                else:
                    r = np.random.rand()
                    if r < 0.45:
                        idx1 = np.random.randint(0, n_pool)
                        new_f1 = np.int16(feature_indices[idx1])
                        if new_f1 == dst_f2[target_idx, j]:
                            new_f1 = np.int16(feature_indices[(idx1 + 1) % n_pool])
                        dst_f1[target_idx, j] = new_f1
                    elif r < 0.90:
                        idx2 = np.random.randint(0, n_pool)
                        new_f2 = np.int16(feature_indices[idx2])
                        if new_f2 == dst_f1[target_idx, j]:
                            new_f2 = np.int16(feature_indices[(idx2 + 1) % n_pool])
                        dst_f2[target_idx, j] = new_f2
                        if dst_w2[target_idx, j] == 0.0:
                            phi = np.random.uniform(-np.pi, np.pi)
                            dst_w1[target_idx, j] = np.float32(np.cos(phi))
                            dst_w2[target_idx, j] = np.float32(np.sin(phi))
                    else:
                        dst_f2[target_idx, j] = np.int16(-1)
                        dst_w1[target_idx, j] = np.float32(1.0)
                        dst_w2[target_idx, j] = np.float32(0.0)

        # Bidirectional Structural Split / Prune Mutation
        if np.random.rand() <= mut_rate:
            b_head = 0
            b_tail = 0
            n_prune = 0
            n_split = 0
            bfs_q[b_tail] = 0
            b_tail += 1

            while b_head < b_tail:
                k = bfs_q[b_head]
                b_head += 1
                if k < 0 or k >= max_nodes:
                    continue
                if dst_f1[target_idx, k] == -1:
                    if (2 * k + 2) < max_nodes:
                        split_list[n_split] = k
                        n_split += 1
                else:
                    lc = int(dst_lc[target_idx, k]) if dst_lc[target_idx, k] > 0 else (2 * k + 1)
                    rc = int(dst_rc[target_idx, k]) if dst_rc[target_idx, k] > 0 else (2 * k + 2)
                    if lc < max_nodes and rc < max_nodes:
                        if k > 0 and dst_f1[target_idx, lc] == -1 and dst_f1[target_idx, rc] == -1:
                            prune_list[n_prune] = k
                            n_prune += 1
                        if b_tail < max_nodes:
                            bfs_q[b_tail] = lc
                            b_tail += 1
                        if b_tail < max_nodes:
                            bfs_q[b_tail] = rc
                            b_tail += 1

            do_prune = (n_prune > 0) and (n_split == 0 or np.random.rand() < prune_prob)
            if do_prune:
                t_int = prune_list[np.random.randint(0, n_prune)]
                dst_f1[target_idx, t_int] = np.int16(-1)
                dst_lc[target_idx, t_int] = np.int16(-1)
                dst_rc[target_idx, t_int] = np.int16(-1)
                if is_oblique:
                    dst_f2[target_idx, t_int] = np.int16(-1)
                    dst_w1[target_idx, t_int] = np.float32(1.0)
                    dst_w2[target_idx, t_int] = np.float32(0.0)
            elif n_split > 0:
                t_leaf = split_list[np.random.randint(0, n_split)]
                new_l = 2 * t_leaf + 1
                new_r = 2 * t_leaf + 2
                idx1 = np.random.randint(0, n_pool)
                dst_f1[target_idx, t_leaf] = np.int16(feature_indices[idx1])
                dst_thresh[target_idx, t_leaf] = np.float32(np.random.normal(0.0, 0.8))
                dst_nan[target_idx, t_leaf] = np.int8(np.random.randint(0, 2))
                if smooth_min >= smooth_max:
                    dst_smooth[target_idx, t_leaf] = np.float32(smooth_min)
                else:
                    dst_smooth[target_idx, t_leaf] = np.float32(np.random.uniform(smooth_min, smooth_max))
                dst_lc[target_idx, t_leaf] = np.int16(new_l)
                dst_rc[target_idx, t_leaf] = np.int16(new_r)

                dst_f1[target_idx, new_l] = np.int16(-1)
                dst_f1[target_idx, new_r] = np.int16(-1)
                dst_lc[target_idx, new_l] = np.int16(-1)
                dst_rc[target_idx, new_l] = np.int16(-1)
                dst_lc[target_idx, new_r] = np.int16(-1)
                dst_rc[target_idx, new_r] = np.int16(-1)
                dst_lw[target_idx, new_l] = np.float32(0.0)
                dst_lw[target_idx, new_r] = np.float32(0.0)

                if is_oblique:
                    if n_pool >= 2 and np.random.rand() < 0.85:
                        idx2 = np.random.randint(0, n_pool)
                        if idx2 == idx1:
                            idx2 = (idx1 + 1) % n_pool
                        phi = np.random.uniform(-np.pi, np.pi)
                        dst_f2[target_idx, t_leaf] = np.int16(feature_indices[idx2])
                        dst_w1[target_idx, t_leaf] = np.float32(np.cos(phi))
                        dst_w2[target_idx, t_leaf] = np.float32(np.sin(phi))
                    else:
                        dst_f2[target_idx, t_leaf] = np.int16(-1)
                        dst_w1[target_idx, t_leaf] = np.float32(1.0)
                        dst_w2[target_idx, t_leaf] = np.float32(0.0)
                    dst_f2[target_idx, new_l] = np.int16(-1)
                    dst_f2[target_idx, new_r] = np.int16(-1)
                    dst_w1[target_idx, new_l] = np.float32(1.0)
                    dst_w1[target_idx, new_r] = np.float32(1.0)
                    dst_w2[target_idx, new_l] = np.float32(0.0)
                    dst_w2[target_idx, new_r] = np.float32(0.0)

        # Polar Angle / Weight Gaussian Mutation
        if is_oblique:
            for j in range(max_nodes):
                if dst_f2[target_idx, j] >= 0:
                    if np.random.rand() < mut_rate:
                        phi = np.arctan2(dst_w2[target_idx, j], dst_w1[target_idx, j]) + np.random.normal(0.0, weight_scale)
                        dst_w1[target_idx, j] = np.float32(np.cos(phi))
                        dst_w2[target_idx, j] = np.float32(np.sin(phi))
                else:
                    dst_w1[target_idx, j] = np.float32(1.0)
                    dst_w2[target_idx, j] = np.float32(0.0)


# =====================================================================
# 3. STANDALONE GENETIC OPERATOR CLASSES (MODULAR / EXTENSIBLE API)
# =====================================================================
class GeneticOperator(ABC):
    """Abstract base class for modular genetic operators."""

    @abstractmethod
    def apply(self, matrices: Dict[str, np.ndarray], **kwargs) -> None:
        pass


@njit
def _jit_crossover(matrix, child_idx, parent2_idx, split_pt):
    max_nodes = matrix.shape[1]
    queue = np.empty(max_nodes, dtype=np.int32)
    head = 0
    tail = 0
    if 0 <= split_pt < max_nodes:
        queue[tail] = split_pt
        tail += 1
    while head < tail:
        u = queue[head]
        head += 1
        matrix[child_idx, u] = matrix[parent2_idx, u]
        left_c = 2 * u + 1
        right_c = 2 * u + 2
        if left_c < max_nodes and tail < max_nodes:
            queue[tail] = left_c
            tail += 1
        if right_c < max_nodes and tail < max_nodes:
            queue[tail] = right_c
            tail += 1


@njit
def _jit_crossover_from_source(dst_matrix, src_matrix, child_idx, parent2_idx, split_pt):
    max_nodes = dst_matrix.shape[1]
    queue = np.empty(max_nodes, dtype=np.int32)
    head = 0
    tail = 0
    if 0 <= split_pt < max_nodes:
        queue[tail] = split_pt
        tail += 1
    while head < tail:
        u = queue[head]
        head += 1
        dst_matrix[child_idx, u] = src_matrix[parent2_idx, u]
        left_c = 2 * u + 1
        right_c = 2 * u + 2
        if left_c < max_nodes and tail < max_nodes:
            queue[tail] = left_c
            tail += 1
        if right_c < max_nodes and tail < max_nodes:
            queue[tail] = right_c
            tail += 1


@njit
def _jit_threshold_mutate(thresholds, mutation_rate, noise_scale):
    for i in range(len(thresholds)):
        if np.random.rand() < mutation_rate:
            thresholds[i] += np.random.normal(0.0, noise_scale)


@njit
def _jit_weight_mutate(w1, w2, f2, mutation_rate, noise_scale):
    for i in range(len(w1)):
        if f2[i] >= 0:
            if np.random.rand() < mutation_rate:
                phi = np.arctan2(w2[i], w1[i]) + np.random.normal(0.0, noise_scale)
                w1[i] = np.cos(phi)
                w2[i] = np.sin(phi)
        else:
            w1[i] = 1.0
            w2[i] = 0.0


@njit
def _jit_nan_mutate(nan_dirs, mutation_rate):
    for i in range(len(nan_dirs)):
        if np.random.rand() < mutation_rate:
            nan_dirs[i] = 1 - nan_dirs[i]


@njit
def _jit_smoothing_mutate(smoothing, f1, mutation_rate, noise_scale, smooth_min=0.5, smooth_max=8.0):
    for i in range(len(smoothing)):
        if f1[i] != -1:
            if smooth_min >= smooth_max:
                smoothing[i] = np.float32(smooth_min)
            elif np.random.rand() < mutation_rate:
                val = float(smoothing[i]) + np.random.normal(0.0, noise_scale)
                if val < smooth_min:
                    val = smooth_min
                elif val > smooth_max:
                    val = smooth_max
                smoothing[i] = np.float32(val)


@njit
def get_tree_topology(feature_mat, left_mat, right_mat, max_nodes):
    """Performs safe bounded BFS to identify active leaves and max node index."""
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


class SoAMatrixCrossover(GeneticOperator):
    """Subtree crossover across all Structure of Arrays (SoA) chromosome matrices."""

    def apply(
        self, matrices: Dict[str, np.ndarray], parent1_idx: int, parent2_idx: int,
        crossover_point: int, source_matrices: Dict[str, np.ndarray] = None
    ) -> None:
        if source_matrices is not None:
            for key in matrices:
                _jit_crossover_from_source(
                    matrices[key], source_matrices[key],
                    parent1_idx, parent2_idx, crossover_point
                )
        else:
            for key in matrices:
                _jit_crossover(matrices[key], parent1_idx, parent2_idx, crossover_point)


class ThresholdGaussianMutation(GeneticOperator):
    """Applies zero-mean Gaussian perturbation to split thresholds."""

    def __init__(self, mutation_rate: float, noise_scale: float = 0.1):
        self.mutation_rate = mutation_rate
        self.noise_scale = noise_scale

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        _jit_threshold_mutate(matrices["threshold_matrix"][tree_idx], self.mutation_rate, self.noise_scale)


class WeightGaussianMutation(GeneticOperator):
    """Mutates oblique linear combination orientation angle phi_k."""

    def __init__(self, mutation_rate: float, noise_scale: float = 0.15):
        self.mutation_rate = mutation_rate
        self.noise_scale = noise_scale

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        if "weight_matrix_1" in matrices and "weight_matrix_2" in matrices and "feature_matrix_2" in matrices:
            _jit_weight_mutate(
                matrices["weight_matrix_1"][tree_idx],
                matrices["weight_matrix_2"][tree_idx],
                matrices["feature_matrix_2"][tree_idx],
                self.mutation_rate,
                self.noise_scale,
            )


class SmoothingGaussianMutation(GeneticOperator):
    """Mutates categorical target-encoding smoothing weight alpha_k in [smooth_min, smooth_max]."""

    def __init__(self, mutation_rate: float, noise_scale: float = 0.5, smooth_min: float = 0.5, smooth_max: float = 8.0):
        self.mutation_rate = mutation_rate
        self.noise_scale = noise_scale
        self.smooth_min = float(smooth_min)
        self.smooth_max = float(smooth_max)

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        _jit_smoothing_mutate(
            matrices["smoothing_matrix"][tree_idx],
            matrices["feature_matrix"][tree_idx],
            self.mutation_rate,
            self.noise_scale,
            self.smooth_min,
            self.smooth_max,
        )


class ObliqueToggleMutation(GeneticOperator):
    """Mutates discrete feature subspace indices and toggles oblique/orthogonal splits."""

    def __init__(self, mutation_rate: float, n_features: int, feature_indices: np.ndarray = None):
        self.mutation_rate = mutation_rate
        self.n_features = n_features
        self.feature_indices = (
            np.asarray(feature_indices, dtype=np.int32)
            if feature_indices is not None
            else np.arange(n_features, dtype=np.int32)
        )

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int, rng=None) -> None:
        local_rng = rng if rng is not None else np.random.default_rng()
        f1_mat = matrices["feature_matrix"][tree_idx]
        n_pool = len(self.feature_indices)
        has_oblique = "feature_matrix_2" in matrices and n_pool >= 2

        if has_oblique:
            f2_mat = matrices["feature_matrix_2"][tree_idx]
            w1_mat = matrices["weight_matrix_1"][tree_idx]
            w2_mat = matrices["weight_matrix_2"][tree_idx]

        for node_idx in range(len(f1_mat)):
            if f1_mat[node_idx] != -1 and local_rng.random() < self.mutation_rate:
                if not has_oblique:
                    f1_mat[node_idx] = int(self.feature_indices[int(local_rng.integers(0, n_pool))])
                else:
                    r = local_rng.random()
                    if r < 0.45:
                        idx1 = int(local_rng.integers(0, n_pool))
                        new_f1 = int(self.feature_indices[idx1])
                        if new_f1 == f2_mat[node_idx]:
                            new_f1 = int(self.feature_indices[(idx1 + 1) % n_pool])
                        f1_mat[node_idx] = new_f1
                    elif r < 0.90:
                        idx2 = int(local_rng.integers(0, n_pool))
                        new_f2 = int(self.feature_indices[idx2])
                        if new_f2 == f1_mat[node_idx]:
                            new_f2 = int(self.feature_indices[(idx2 + 1) % n_pool])
                        f2_mat[node_idx] = new_f2
                        if w2_mat[node_idx] == 0.0:
                            phi = float(local_rng.uniform(-np.pi, np.pi))
                            w1_mat[node_idx] = np.cos(phi)
                            w2_mat[node_idx] = np.sin(phi)
                    else:
                        f2_mat[node_idx] = -1
                        w1_mat[node_idx] = 1.0
                        w2_mat[node_idx] = 0.0


class NaNBitFlipMutation(GeneticOperator):
    """Stochastically flips missing value (NaN) default branch direction."""

    def __init__(self, mutation_rate: float):
        self.mutation_rate = mutation_rate

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int) -> None:
        _jit_nan_mutate(matrices["nan_direction_matrix"][tree_idx], self.mutation_rate)


class NodeSplitMutation(GeneticOperator):
    """Bidirectional structural mutation: dynamically splits leaves or prunes internal nodes."""

    def __init__(
        self, mutation_rate: float, max_nodes: int, n_features: int,
        feature_indices: np.ndarray = None, prune_prob: float = 0.5,
        smooth_min: float = 0.5, smooth_max: float = 8.0
    ):
        self.mutation_rate = mutation_rate
        self.max_nodes = max_nodes
        self.n_features = n_features
        self.prune_prob = float(prune_prob)
        self.smooth_min = float(smooth_min)
        self.smooth_max = float(smooth_max)
        self.feature_indices = (
            np.asarray(feature_indices, dtype=np.int32)
            if feature_indices is not None
            else np.arange(n_features, dtype=np.int32)
        )

    def apply(self, matrices: Dict[str, np.ndarray], tree_idx: int, rng=None) -> None:
        local_rng = rng if rng is not None else np.random.default_rng()
        if local_rng.random() > self.mutation_rate:
            return

        f_mat = matrices["feature_matrix"][tree_idx]
        l_mat = matrices["left_child_matrix"][tree_idx]
        r_mat = matrices["right_child_matrix"][tree_idx]
        t_mat = matrices["threshold_matrix"][tree_idx]
        w_mat = matrices["leaf_weight_matrix"][tree_idx]
        n_mat = matrices["nan_direction_matrix"][tree_idx]
        s_mat = matrices["smoothing_matrix"][tree_idx]
        n_pool = len(self.feature_indices)

        reachable_leaves = []
        prunable_internals = []
        queue = [0]
        while queue:
            k = queue.pop(0)
            if k < 0 or k >= self.max_nodes:
                continue
            if f_mat[k] == -1:
                reachable_leaves.append(k)
            else:
                left_c = int(l_mat[k]) if l_mat[k] > 0 else (2 * k + 1)
                right_c = int(r_mat[k]) if r_mat[k] > 0 else (2 * k + 2)
                if left_c < self.max_nodes and right_c < self.max_nodes:
                    if k > 0 and f_mat[left_c] == -1 and f_mat[right_c] == -1:
                        prunable_internals.append(k)
                    queue.append(left_c)
                    queue.append(right_c)

        splittable_leaves = [k for k in reachable_leaves if (2 * k + 2) < self.max_nodes]
        do_prune = (len(prunable_internals) > 0) and (len(splittable_leaves) == 0 or local_rng.random() < self.prune_prob)

        if do_prune:
            target_internal = int(local_rng.choice(prunable_internals))
            f_mat[target_internal] = -1
            l_mat[target_internal] = -1
            r_mat[target_internal] = -1
            if "feature_matrix_2" in matrices:
                matrices["feature_matrix_2"][tree_idx, target_internal] = -1
                matrices["weight_matrix_1"][tree_idx, target_internal] = 1.0
                matrices["weight_matrix_2"][tree_idx, target_internal] = 0.0
            return

        if len(splittable_leaves) == 0:
            return

        target_leaf = int(local_rng.choice(splittable_leaves))
        new_left_idx = 2 * target_leaf + 1
        new_right_idx = 2 * target_leaf + 2

        idx1 = int(local_rng.integers(0, n_pool))
        f_mat[target_leaf] = int(self.feature_indices[idx1])
        t_mat[target_leaf] = local_rng.normal(0.0, 0.8)
        n_mat[target_leaf] = int(local_rng.integers(0, 2))
        if self.smooth_min >= self.smooth_max:
            s_mat[target_leaf] = np.float32(self.smooth_min)
        else:
            s_mat[target_leaf] = np.float32(local_rng.uniform(self.smooth_min, self.smooth_max))
        l_mat[target_leaf] = new_left_idx
        r_mat[target_leaf] = new_right_idx

        f_mat[new_left_idx] = -1
        f_mat[new_right_idx] = -1
        l_mat[new_left_idx] = -1
        r_mat[new_left_idx] = -1
        l_mat[new_right_idx] = -1
        r_mat[new_right_idx] = -1
        w_mat[new_left_idx] = 0.0
        w_mat[new_right_idx] = 0.0

        if "feature_matrix_2" in matrices:
            if n_pool >= 2 and local_rng.random() < 0.85:
                idx2 = int(local_rng.integers(0, n_pool))
                if idx2 == idx1:
                    idx2 = (idx1 + 1) % n_pool
                phi = float(local_rng.uniform(-np.pi, np.pi))
                matrices["feature_matrix_2"][tree_idx, target_leaf] = int(self.feature_indices[idx2])
                matrices["weight_matrix_1"][tree_idx, target_leaf] = np.cos(phi)
                matrices["weight_matrix_2"][tree_idx, target_leaf] = np.sin(phi)
            else:
                matrices["feature_matrix_2"][tree_idx, target_leaf] = -1
                matrices["weight_matrix_1"][tree_idx, target_leaf] = 1.0
                matrices["weight_matrix_2"][tree_idx, target_leaf] = 0.0

            matrices["feature_matrix_2"][tree_idx, new_left_idx] = -1
            matrices["feature_matrix_2"][tree_idx, new_right_idx] = -1
            matrices["weight_matrix_1"][tree_idx, new_left_idx] = 1.0
            matrices["weight_matrix_1"][tree_idx, new_right_idx] = 1.0
            matrices["weight_matrix_2"][tree_idx, new_left_idx] = 0.0
            matrices["weight_matrix_2"][tree_idx, new_right_idx] = 0.0
