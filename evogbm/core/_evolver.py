"""
EvoGBM Population Lifecycle and Evolutionary Manager Module
=============================================================

Manages genetic population cycles including tournament selection, subtree crossover,
elitism preservation, and generational progress across Structure of Arrays matrices
via fused Numba JIT compilation.
"""

from typing import Dict, List, Optional
import numpy as np
from ._metrics import BaseFitnessEvaluator, optimize_population_leaves_jit
from ._genetics import (
    GeneticOperator,
    NaNBitFlipMutation,
    NodeSplitMutation,
    ObliqueToggleMutation,
    SmoothingGaussianMutation,
    SoAMatrixCrossover,
    ThresholdGaussianMutation,
    WeightGaussianMutation,
    jit_evolve_generation,
)

_STANDARD_MUTATION_TYPES = (
    ThresholdGaussianMutation,
    WeightGaussianMutation,
    ObliqueToggleMutation,
    NaNBitFlipMutation,
    NodeSplitMutation,
    SmoothingGaussianMutation,
)


class PopulationEvolver:
    """Orchestrates generational evolution of an SoA decision tree population."""

    def __init__(
        self,
        matrices: Dict[str, np.ndarray],
        evaluator: Optional[BaseFitnessEvaluator],
        mutations: List[GeneticOperator],
        crossover: GeneticOperator,
        elitism_ratio: float = 0.1,
        culling_ratio: float = 0.5,
        tournament_size: int = 3,
        feature_indices: Optional[np.ndarray] = None,
        has_categoricals: bool = False,
        mutation_rate: float = 0.08,
        prune_prob: float = 0.5,
        smooth_min: float = 0.5,
        smooth_max: float = 8.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.matrices = matrices
        self.evaluator = evaluator
        self.mutations = mutations
        self.crossover = crossover
        self.rng = rng if rng is not None else np.random.default_rng()

        self.n_estimators = matrices["feature_matrix"].shape[0]
        self.n_nodes = matrices["feature_matrix"].shape[1]

        self.n_elite = max(1, int(self.n_estimators * elitism_ratio))
        self.n_cull = max(1, int(self.n_estimators * culling_ratio))
        self.tournament_size = max(2, tournament_size)
        self.is_oblique = "feature_matrix_2" in matrices
        self.has_categoricals = bool(has_categoricals)
        self.mutation_rate = float(mutation_rate)
        self.prune_prob = float(prune_prob)
        self.smooth_min = float(smooth_min)
        self.smooth_max = float(smooth_max)

        # Pre-allocate scratch source arrays once per boosting channel
        self._src_matrices = {k: np.empty_like(v) for k, v in matrices.items()}
        self._dummy_i16 = np.empty((1, 1), dtype=np.int16)
        self._dummy_f32 = np.empty((1, 1), dtype=np.float32)

        # Extract feature pool & mutation step scales from operators if present
        self.thresh_scale = 0.1
        self.weight_scale = 0.15
        self.smooth_scale = 0.5
        inferred_pool = None
        for op in self.mutations:
            if isinstance(op, ThresholdGaussianMutation):
                self.thresh_scale = float(op.noise_scale)
            elif isinstance(op, WeightGaussianMutation):
                self.weight_scale = float(op.noise_scale)
            elif isinstance(op, SmoothingGaussianMutation):
                self.smooth_scale = float(op.noise_scale)
            if inferred_pool is None and hasattr(op, "feature_indices"):
                inferred_pool = np.asarray(op.feature_indices, dtype=np.int32)

        if feature_indices is not None:
            self.feature_indices = np.asarray(feature_indices, dtype=np.int32)
        elif inferred_pool is not None:
            self.feature_indices = inferred_pool
        else:
            max_f = max(1, int(np.max(matrices["feature_matrix"])) + 1)
            self.feature_indices = np.arange(max_f, dtype=np.int32)

        # Check whether all configured operators match the fused JIT fast path
        self._use_fused_jit = (
            (crossover is None or isinstance(crossover, SoAMatrixCrossover))
            and all(isinstance(op, _STANDARD_MUTATION_TYPES) for op in self.mutations)
        )

    def evaluate_population_gradients(
        self, X: np.ndarray, target_sums: np.ndarray, counts: np.ndarray,
        prior: float, cat_features: np.ndarray,
        gradients: np.ndarray, hessians: np.ndarray,
        gamma: float, lambda_reg: float,
        sample_weights: Optional[np.ndarray] = None,
        has_categoricals: Optional[bool] = None,
    ) -> np.ndarray:
        """
        Analytically optimizes leaf weights in parallel across all candidate trees
        using second-order Taylor gradients/Hessians.
        """
        f2_mat = self.matrices["feature_matrix_2"] if self.is_oblique else None
        w1_mat = self.matrices["weight_matrix_1"] if self.is_oblique else None
        w2_mat = self.matrices["weight_matrix_2"] if self.is_oblique else None

        n_features = X.shape[1]
        if cat_features.dtype == np.bool_ and len(cat_features) == n_features:
            is_cat_mask = cat_features
            has_cat = bool(np.any(is_cat_mask)) if has_categoricals is None else bool(has_categoricals)
        else:
            is_cat_mask = np.zeros(n_features, dtype=np.bool_)
            for c in cat_features:
                if 0 <= int(c) < n_features:
                    is_cat_mask[int(c)] = True
            has_cat = (len(cat_features) > 0) if has_categoricals is None else bool(has_categoricals)

        return optimize_population_leaves_jit(
            X,
            self.matrices["feature_matrix"],
            self.matrices["threshold_matrix"],
            self.matrices["left_child_matrix"],
            self.matrices["right_child_matrix"],
            self.matrices["leaf_weight_matrix"],
            self.matrices["nan_direction_matrix"],
            target_sums,
            counts,
            self.matrices["smoothing_matrix"],
            np.float32(prior),
            is_cat_mask,
            has_cat,
            gradients,
            hessians,
            np.float32(lambda_reg),
            np.float32(gamma),
            feature_mat_2=f2_mat,
            weight_mat_1=w1_mat,
            weight_mat_2=w2_mat,
            sample_weights=sample_weights,
        )

    def _tournament_select(self, fitness_scores: np.ndarray) -> int:
        candidates = self.rng.integers(0, self.n_estimators, size=self.tournament_size)
        best_cand = candidates[0]
        best_val = fitness_scores[best_cand]
        for c in candidates[1:]:
            if fitness_scores[c] > best_val:
                best_val = fitness_scores[c]
                best_cand = c
        return int(best_cand)

    def evolve_generation(self, fitness_scores: np.ndarray) -> None:
        """
        Advances the population by one generation:
        1. Elitism preservation.
        2. Tournament selection + binary subtree crossover.
        3. Domain-specific mutations.
        """
        ranked_indices = np.argsort(fitness_scores)[::-1]

        if self._use_fused_jit:
            curr_mut = self.mutation_rate
            for op in self.mutations:
                if hasattr(op, "mutation_rate"):
                    curr_mut = float(op.mutation_rate)
                    break

            for key, arr in self.matrices.items():
                np.copyto(self._src_matrices[key], arr)

            dst = self.matrices
            src = self._src_matrices
            has_obl = self.is_oblique

            jit_evolve_generation(
                dst["feature_matrix"],
                dst["threshold_matrix"],
                dst["left_child_matrix"],
                dst["right_child_matrix"],
                dst["leaf_weight_matrix"],
                dst["nan_direction_matrix"],
                dst["smoothing_matrix"],
                dst["feature_matrix_2"] if has_obl else self._dummy_i16,
                dst["weight_matrix_1"] if has_obl else self._dummy_f32,
                dst["weight_matrix_2"] if has_obl else self._dummy_f32,
                src["feature_matrix"],
                src["threshold_matrix"],
                src["left_child_matrix"],
                src["right_child_matrix"],
                src["leaf_weight_matrix"],
                src["nan_direction_matrix"],
                src["smoothing_matrix"],
                src["feature_matrix_2"] if has_obl else self._dummy_i16,
                src["weight_matrix_1"] if has_obl else self._dummy_f32,
                src["weight_matrix_2"] if has_obl else self._dummy_f32,
                np.asarray(fitness_scores, dtype=np.float64),
                ranked_indices.astype(np.int64),
                self.n_elite,
                self.tournament_size,
                has_obl,
                self.has_categoricals,
                self.feature_indices,
                float(curr_mut),
                self.thresh_scale,
                self.weight_scale,
                self.smooth_scale,
                self.prune_prob,
                self.smooth_min,
                self.smooth_max,
            )
            return

        # Fallback for custom third-party GeneticOperator instances
        for key, arr in self.matrices.items():
            np.copyto(self._src_matrices[key], arr)

        elite_indices = ranked_indices[:self.n_elite]
        for idx, elite_src in enumerate(elite_indices):
            for key in self.matrices:
                self.matrices[key][idx] = self._src_matrices[key][elite_src]

        max_internal = max(1, self.n_nodes // 2)
        for target_idx in range(self.n_elite, self.n_estimators):
            p1 = self._tournament_select(fitness_scores)
            p2 = self._tournament_select(fitness_scores)
            for key in self.matrices:
                self.matrices[key][target_idx] = self._src_matrices[key][p1]

            if self.crossover is not None and p1 != p2 and max_internal > 1:
                k_cross = int(self.rng.integers(1, max_internal))
                self.crossover.apply(
                    self.matrices,
                    parent1_idx=target_idx,
                    parent2_idx=p2,
                    crossover_point=k_cross,
                    source_matrices=self._src_matrices,
                )

            for mutation_op in self.mutations:
                try:
                    mutation_op.apply(self.matrices, tree_idx=target_idx, rng=self.rng)
                except TypeError:
                    mutation_op.apply(self.matrices, tree_idx=target_idx)
