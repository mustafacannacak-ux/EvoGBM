"""
Population management for one boosting round: tournament selection, subtree
crossover, mutation and elitism. Uses the fused Numba kernel when all
operators are the built-in ones and falls back to plain Python otherwise.
"""

from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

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
from ._metrics import evaluate_population_jit, take_rows_jit

_STANDARD_MUTATION_TYPES = (
    ThresholdGaussianMutation,
    WeightGaussianMutation,
    ObliqueToggleMutation,
    NaNBitFlipMutation,
    NodeSplitMutation,
    SmoothingGaussianMutation,
)

# Argument order of the ten chromosome arrays in jit_evolve_generation
_GENE_KEYS = (
    "feature_matrix",
    "threshold_matrix",
    "left_child_matrix",
    "right_child_matrix",
    "leaf_weight_matrix",
    "nan_direction_matrix",
    "smoothing_matrix",
    "feature_matrix_2",
    "weight_matrix_1",
    "weight_matrix_2",
)

# Mutation rate falls linearly to 30% of its base value over the generations
_MUTATION_DECAY = 0.7


class RoundData(NamedTuple):
    """Training rows of one boosting round, laid out one feature per row."""

    X_cols: np.ndarray  # float32 (n_features, n_samples)
    cat_slot: np.ndarray  # int32 (n_features,), row in target_sums/counts or -1
    target_sums: np.ndarray  # float32 (n_categorical, n_samples)
    counts: np.ndarray  # float64 (n_categorical, n_samples)
    gradients: np.ndarray  # float32 (n_samples,)
    hessians: np.ndarray  # float32 (n_samples,)
    sample_weights: np.ndarray  # float64 (n_samples,), empty when unweighted

    def take(self, rows: np.ndarray, sample_weights: Optional[np.ndarray]) -> "RoundData":
        """Row subset with its own weights."""
        return RoundData(
            take_rows_jit(self.X_cols, rows),
            self.cat_slot,
            take_rows_jit(self.target_sums, rows),
            take_rows_jit(self.counts, rows),
            self.gradients[rows],
            self.hessians[rows],
            np.empty(0) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64),
        )


class PopulationEvolver:
    """Orchestrates generational evolution of an SoA decision tree population."""

    def __init__(
        self,
        matrices: Dict[str, np.ndarray],
        mutations: List[GeneticOperator],
        crossover: Optional[GeneticOperator],
        feature_indices: np.ndarray,
        elitism_ratio: float = 0.1,
        tournament_size: int = 3,
        has_categoricals: bool = False,
        mutation_rate: float = 0.08,
        prune_prob: float = 0.5,
        smooth_min: float = 0.5,
        smooth_max: float = 8.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.matrices = matrices
        self.mutations = mutations
        self.crossover = crossover
        self.feature_indices = np.asarray(feature_indices, dtype=np.int32)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.population_size, self.n_nodes = matrices["feature_matrix"].shape
        self.n_elite = min(self.population_size, max(1, int(self.population_size * elitism_ratio)))
        self.tournament_size = int(tournament_size)
        self.is_oblique = "feature_matrix_2" in matrices
        self.has_categoricals = bool(has_categoricals)
        self.mutation_rate = float(mutation_rate)
        self._current_rate = self.mutation_rate
        self.prune_prob = float(prune_prob)
        self.smooth_min = float(smooth_min)
        self.smooth_max = float(smooth_max)

        # The next generation is written here, then the two buffers trade places.
        self._spare = {k: np.empty_like(v) for k, v in matrices.items()}

        # Axis-aligned trees have no second feature; the kernels see f2 = -1.
        shape = (self.population_size, self.n_nodes)
        self._no_oblique = {} if self.is_oblique else {
            "feature_matrix_2": np.full(shape, -1, dtype=np.int32),
            "weight_matrix_1": np.ones(shape, dtype=np.float32),
            "weight_matrix_2": np.zeros(shape, dtype=np.float32),
        }

        # Fitness of trees carried over unchanged from the previous generation
        self._elite_fitness = np.empty(0, dtype=np.float64)

        scales = {type(op): op.noise_scale for op in mutations if hasattr(op, "noise_scale")}
        self.thresh_scale = float(scales.get(ThresholdGaussianMutation, 0.1))
        self.weight_scale = float(scales.get(WeightGaussianMutation, 0.15))
        self.smooth_scale = float(scales.get(SmoothingGaussianMutation, 0.5))

        # The fused kernel only knows the built-in operators.
        self._use_fused_jit = (
            (crossover is None or isinstance(crossover, SoAMatrixCrossover))
            and all(isinstance(op, _STANDARD_MUTATION_TYPES) for op in mutations)
        )

    def _gene_arrays(self, matrices: Dict[str, np.ndarray]) -> List[np.ndarray]:
        return [matrices[k] if k in matrices else self._no_oblique[k] for k in _GENE_KEYS]

    def evaluate(self, data: RoundData, prior: float, gamma: float, lambda_reg: float) -> np.ndarray:
        """Solve leaf weights and return the fitness of every tree.

        Elites were copied together with their leaf weights, so only the new
        offspring have to be evaluated.
        """
        n_known = len(self._elite_fitness)
        fitness = np.empty(self.population_size, dtype=np.float64)
        fitness[:n_known] = self._elite_fitness
        f1, thresh, left, right, leaf_w, nan_dir, smooth, f2, w1, w2 = self._gene_arrays(self.matrices)
        evaluate_population_jit(
            data.X_cols, data.cat_slot, data.target_sums, data.counts, np.float32(prior),
            f1, f2, w1, w2, thresh, left, right, nan_dir, smooth, leaf_w,
            data.gradients, data.hessians, data.sample_weights,
            np.float32(lambda_reg), np.float32(gamma), n_known, fitness,
        )
        return fitness

    def run(
        self, data: RoundData, generations: int, prior: float, gamma: float, lambda_reg: float
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """Evolve for `generations` steps and return the best tree seen and its fitness."""
        self._elite_fitness = np.empty(0, dtype=np.float64)
        best_fitness = -np.inf
        best_tree = None
        for gen in range(generations):
            progress = gen / max(1, generations - 1)
            self._set_mutation_rate(self.mutation_rate * (1.0 - _MUTATION_DECAY * progress))

            fitness = self.evaluate(data, prior, gamma, lambda_reg)
            gen_best = int(np.argmax(fitness))
            if best_tree is None or fitness[gen_best] > best_fitness:
                best_fitness = float(fitness[gen_best])
                best_tree = {k: v[gen_best].copy() for k, v in self.matrices.items()}

            if gen < generations - 1:
                self.evolve_generation(fitness)
        return best_tree, best_fitness

    def _set_mutation_rate(self, rate: float) -> None:
        self._current_rate = rate
        for op in self.mutations:
            if hasattr(op, "mutation_rate"):
                op.mutation_rate = rate

    def _tournament_select(self, fitness_scores: np.ndarray) -> int:
        candidates = self.rng.integers(0, self.population_size, size=self.tournament_size)
        return int(candidates[np.argmax(fitness_scores[candidates])])

    def evolve_generation(self, fitness_scores: np.ndarray) -> None:
        """
        Advances the population by one generation:
        1. Elitism preservation.
        2. Tournament selection + binary subtree crossover.
        3. Domain-specific mutations.
        """
        ranked = np.argsort(fitness_scores)[::-1].astype(np.int64)
        parents, children = self.matrices, self._spare

        if self._use_fused_jit:
            jit_evolve_generation(
                *self._gene_arrays(children),
                *self._gene_arrays(parents),
                fitness_scores,
                ranked,
                self.n_elite,
                self.tournament_size,
                self.is_oblique,
                self.has_categoricals,
                self.feature_indices,
                float(self._current_rate),
                self.thresh_scale,
                self.weight_scale,
                self.smooth_scale,
                self.prune_prob,
                self.smooth_min,
                self.smooth_max,
            )
        else:
            self._evolve_in_python(parents, children, fitness_scores, ranked)

        self.matrices, self._spare = children, parents
        self._elite_fitness = fitness_scores[ranked[:self.n_elite]]

    def _evolve_in_python(self, parents, children, fitness_scores, ranked) -> None:
        """Slow path for user-written GeneticOperator subclasses."""
        for key, child in children.items():
            child[:self.n_elite] = parents[key][ranked[:self.n_elite]]

        max_internal = max(1, self.n_nodes // 2)
        for target_idx in range(self.n_elite, self.population_size):
            p1 = self._tournament_select(fitness_scores)
            p2 = self._tournament_select(fitness_scores)
            for key, child in children.items():
                child[target_idx] = parents[key][p1]

            if self.crossover is not None and p1 != p2 and max_internal > 1:
                self.crossover.apply(
                    children,
                    parent1_idx=target_idx,
                    parent2_idx=p2,
                    crossover_point=int(self.rng.integers(1, max_internal)),
                    source_matrices=parents,
                )

            for op in self.mutations:
                op.apply(children, tree_idx=target_idx, rng=self.rng)
