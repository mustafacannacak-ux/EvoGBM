"""
EvoBoost Population Lifecycle and Evolutionary Manager Module
=============================================================

Manages genetic population cycles including rank selection, crossover,
elitism preservation, culling, and generational progress across Structure of Arrays matrices.
"""

import numpy as np
from typing import Dict, List, Optional
from ._metrics import BaseFitnessEvaluator, optimize_tree_leaves_jit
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
                 culling_ratio: float = 0.5):
        self.matrices = matrices
        self.evaluator = evaluator
        self.mutations = mutations
        self.crossover = crossover
        self.cuda_engine = cuda_engine

        self.n_estimators = matrices['feature_matrix'].shape[0]
        self.n_nodes = matrices['feature_matrix'].shape[1]

        self.n_elite = max(1, int(self.n_estimators * elitism_ratio))
        self.n_cull = max(1, int(self.n_estimators * culling_ratio))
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
        Analytically optimizes leaf weights for all trees in the population
        using first- and second-order loss gradients. Accounts for oblique matrices if present
        and applies sample weights (e.g. GOSS) during accumulation.
        """
        fitness_scores = np.zeros(self.n_estimators, dtype=np.float32)

        f2_mat = self.matrices['feature_matrix_2'] if self.is_oblique else None
        w1_mat = self.matrices['weight_matrix_1'] if self.is_oblique else None
        w2_mat = self.matrices['weight_matrix_2'] if self.is_oblique else None

        for tree_idx in range(self.n_estimators):
            f2_row = f2_mat[tree_idx] if self.is_oblique else None
            w1_row = w1_mat[tree_idx] if self.is_oblique else None
            w2_row = w2_mat[tree_idx] if self.is_oblique else None

            score, _ = optimize_tree_leaves_jit(
                X,
                self.matrices['feature_matrix'][tree_idx],
                self.matrices['threshold_matrix'][tree_idx],
                self.matrices['left_child_matrix'][tree_idx],
                self.matrices['right_child_matrix'][tree_idx],
                self.matrices['leaf_weight_matrix'][tree_idx],
                self.matrices['nan_direction_matrix'][tree_idx],
                target_sums,
                counts,
                self.matrices['smoothing_matrix'][tree_idx],
                np.float32(prior),
                cat_features,
                gradients,
                hessians,
                np.float32(lambda_reg),
                np.float32(gamma),
                feature_row_2=f2_row,
                weight_row_1=w1_row,
                weight_row_2=w2_row,
                sample_weights=sample_weights
            )
            fitness_scores[tree_idx] = score

        return fitness_scores


    def evolve_generation(self, fitness_scores: np.ndarray):
        """
        Advances the population by one generation:
        1. Preserves elite individuals unchanged.
        2. Replaces culled bottom-performers with offspring via crossover.
        3. Stochastically mutates non-elite individuals.
        """
        ranked_indices = np.argsort(fitness_scores)[::-1]

        elite_indices = ranked_indices[:self.n_elite]
        culled_indices = ranked_indices[-self.n_cull:]
        survivor_indices = ranked_indices[self.n_elite : -self.n_cull]

        # 1. Cull bottom performers and generate offspring via crossover
        for dead_idx in culled_indices:
            p1 = np.random.choice(elite_indices)
            p2 = np.random.choice(survivor_indices if len(survivor_indices) > 0 else elite_indices)

            crossover_point = np.random.randint(1, self.n_nodes - 1)

            for key in self.matrices:
                self.matrices[key][dead_idx] = self.matrices[key][p1].copy()

            self.crossover.apply(self.matrices, parent1_idx=dead_idx,
                                 parent2_idx=p2, crossover_point=crossover_point)

        # 2. Apply genetic mutations
        for mut_idx in list(culled_indices) + list(survivor_indices):
            for mutation_op in self.mutations:
                mutation_op.apply(self.matrices, tree_idx=mut_idx)
