"""
EvoBoost Population Lifecycle and Evolutionary Manager Module
=============================================================

Manages genetic population cycles including rank selection, crossover,
elitism preservation, culling, and generational progress across Structure of Arrays matrices.
"""

import numpy as np
from typing import Dict, List, Optional
from ._metrics import BaseFitnessEvaluator, optimize_tree_leaves_jit, optimize_population_leaves_jit
from ._genetics import GeneticOperator
from ._cuda_engine import EvoCudaEngine


class PopulationEvolver:
    """
    Orchestrates the generational evolution of a decision tree population.
    """
    def __init__(self,
                 matrices: Dict[str, np.ndarray],
                 evaluator: Optional[BaseFitnessEvaluator],
                 mutations: List[GeneticOperator],
                 crossover: GeneticOperator,
                 cuda_engine: EvoCudaEngine,
                 elitism_ratio: float = 0.1,
                 culling_ratio: float = 0.5,
                 tournament_size: int = 3):
        self.matrices = matrices
        self.evaluator = evaluator
        self.mutations = mutations
        self.crossover = crossover
        self.cuda_engine = cuda_engine

        self.n_estimators = matrices['feature_matrix'].shape[0]
        self.n_nodes = matrices['feature_matrix'].shape[1]

        self.n_elite = max(1, int(self.n_estimators * elitism_ratio))
        self.n_cull = max(1, int(self.n_estimators * culling_ratio))
        self.tournament_size = max(2, tournament_size)
        self.is_oblique = 'feature_matrix_2' in matrices

    def evaluate_population_residuals(self, y: np.ndarray, gamma: float, lambda_reg: float) -> np.ndarray:
        """
        Evaluates population fitness based on direct residual metric evaluations.
        """
        fitness_scores = np.zeros(self.n_estimators, dtype=np.float32)
        all_predictions = self.cuda_engine.predict_population(self.matrices)

        for tree_idx in range(self.n_estimators):
            y_pred = all_predictions[tree_idx]
            leaf_weights = self.matrices['leaf_weight_matrix'][tree_idx]
            score = self.evaluator.evaluate(y, y_pred, leaf_weights, gamma, lambda_reg)
            fitness_scores[tree_idx] = score

        return fitness_scores

    def evaluate_population_gradients(
        self, X: np.ndarray, target_sums: np.ndarray, counts: np.ndarray,
        prior: float, cat_features: np.ndarray,
        gradients: np.ndarray, hessians: np.ndarray,
        gamma: float, lambda_reg: float,
        sample_weights: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Analytically optimizes leaf weights in parallel across all trees in the population
        using first- and second-order loss gradients (Eq. 3.9 and Eq. 3.11).
        """
        f2_mat = self.matrices['feature_matrix_2'] if self.is_oblique else None
        w1_mat = self.matrices['weight_matrix_1'] if self.is_oblique else None
        w2_mat = self.matrices['weight_matrix_2'] if self.is_oblique else None

        fitness_scores = optimize_population_leaves_jit(
            X,
            self.matrices['feature_matrix'],
            self.matrices['threshold_matrix'],
            self.matrices['left_child_matrix'],
            self.matrices['right_child_matrix'],
            self.matrices['leaf_weight_matrix'],
            self.matrices['nan_direction_matrix'],
            target_sums,
            counts,
            self.matrices['smoothing_matrix'],
            np.float32(prior),
            cat_features,
            gradients,
            hessians,
            np.float32(lambda_reg),
            np.float32(gamma),
            feature_mat_2=f2_mat,
            weight_mat_1=w1_mat,
            weight_mat_2=w2_mat,
            sample_weights=sample_weights
        )

        return fitness_scores

    def _tournament_select(self, fitness_scores: np.ndarray) -> int:
        """Selects parent index via k_tour tournament competition."""
        candidates = np.random.randint(0, self.n_estimators, size=self.tournament_size)
        best_cand = candidates[0]
        best_val = fitness_scores[best_cand]
        for c in candidates[1:]:
            if fitness_scores[c] > best_val:
                best_val = fitness_scores[c]
                best_cand = c
        return int(best_cand)

    def evolve_generation(self, fitness_scores: np.ndarray):
        """
        Advances the population by one generation:
        1. Preserves top elite individuals unchanged (Elitism).
        2. Selects parents via tournament selection (k_tour) and generates offspring.
        3. Applies stochastic continuous and discrete mutations to non-elite offspring.
        """
        ranked_indices = np.argsort(fitness_scores)[::-1]
        elite_indices = ranked_indices[:self.n_elite]

        prev_matrices = {k: v.copy() for k, v in self.matrices.items()}

        # 1. Preserve elite individuals at top slots unchanged
        for idx, elite_src in enumerate(elite_indices):
            for key in self.matrices:
                self.matrices[key][idx] = prev_matrices[key][elite_src]

        # 2. Fill remaining population slots via tournament selection, subtree crossover & mutations
        max_internal = max(1, self.n_nodes // 2)
        for target_idx in range(self.n_elite, self.n_estimators):
            p1 = self._tournament_select(fitness_scores)
            p2 = self._tournament_select(fitness_scores)
            for key in self.matrices:
                self.matrices[key][target_idx] = prev_matrices[key][p1]

            # Apply Subtree Crossover at a random internal node k_cross in [1, max_internal - 1]
            if self.crossover is not None and p1 != p2 and max_internal > 1:
                k_cross = int(np.random.randint(1, max_internal))
                self.crossover.apply(
                    self.matrices,
                    parent1_idx=target_idx,
                    parent2_idx=p2,
                    crossover_point=k_cross,
                    source_matrices=prev_matrices
                )

            # Apply stochastic mutations to offspring
            for mutation_op in self.mutations:
                mutation_op.apply(self.matrices, tree_idx=target_idx)
