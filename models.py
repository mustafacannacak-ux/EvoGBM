"""
EvoBoost: Evolutionary Gradient Boosted Decision Trees
======================================================

SOLID and Object-Oriented Programming (OOP) Architecture:
---------------------------------------------------------
1. Single Responsibility Principle (SRP):
   - `BaseEvoBoost`: Manages population lifecycle, evolutionary coordination,
     hardware abstraction, multi-class loops, GOSS sampling, and C-code export.
   - `EvoBoostClassifier`: Specializes binary cross-entropy and multi-class Softmax,
     class label decoding, and probability calibration (`predict_proba`).
   - `EvoBoostRegressor`: Specializes continuous squared error loss and numeric predictions.

2. Open/Closed Principle (OCP):
   - Pluggable custom objectives (`objective=callable`) allow user-defined losses
     without modifying the underlying core engine.

3. Liskov Substitution Principle (LSP):
   - `EvoBoostClassifier` and `EvoBoostRegressor` conform to Scikit-Learn's `BaseEstimator`
     contract as seamless drop-in replacements for `XGBClassifier` or `LGBMClassifier`.

4. Interface Segregation Principle (ISP):
   - Clean segregation via `ClassifierMixin` and `RegressorMixin`.

5. Dependency Inversion Principle (DIP):
   - High-level abstractions (`BaseLoss`, `GeneticOperator`, `EvoCudaEngine`) decouple
     mathematical definitions from hardware execution.

State-of-the-Art Capabilities:
------------------------------
- Oblique Splits: Evolving arbitrary linear hyperplanes (w1*x1 + w2*x2 >= theta).
- Multi-Class Classification: Vectorized Softmax cross-entropy (multi-tree per round).
- GOSS (Gradient-Based One-Side Sampling): Accelerated convergence via gradient-weighted subsampling.
- CatBoost Ordered Target Encoding: Native DataFrame support and target leakage prevention.
- CatBoost Ordered Boosting: Permutation-based gradient estimation eliminating prediction shift.
- DART (Tree Dropout): Prevents over-specialization by masking sub-ensembles.
- Standalone C-Code Generation: Zero-dependency ANSI C99 model export (`to_c_code`).
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Union, Optional, Dict, Any, Callable
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.multiclass import unique_labels

# Core mathematical, genetic, and execution engines
from core._metrics import (
    BaseLoss,
    SquaredErrorLoss,
    BinaryCrossEntropyLoss,
    SoftmaxCrossEntropyLoss,
    CustomObjectiveLoss
)
from core._genetics import (
    predict_tree_cpu,
    SoAMatrixCrossover,
    ThresholdGaussianMutation,
    WeightGaussianMutation,
    ObliqueToggleMutation,
    NaNBitFlipMutation,
    NodeSplitMutation
)
from core._evolver import PopulationEvolver
from core._encoder import EvoTargetEncoder
from core._cuda_engine import EvoCudaEngine


# =====================================================================
# 1. ABSTRACT BASE MODEL (BASE ESTIMATOR - OOP & SOLID)
# =====================================================================
class BaseEvoBoost(BaseEstimator, ABC):
    """
    Abstract base class encapsulating common behavior, population lifecycle,
    hardware acceleration, GOSS sampling, multi-class loops, and C-code export.
    """

    def __init__(
        self,
        n_estimators: int = 30,
        learning_rate: float = 0.15,
        booster: str = "gbtree",             # "gbtree" (standard) or "dart" (dropout boosting)
        rate_drop: float = 0.1,              # DART tree dropout rate
        skip_drop: float = 0.5,              # DART probability of skipping dropout step
        ordered_boosting: bool = False,      # CatBoost-style ordered gradient estimation
        goss: bool = False,                  # Gradient-based One-Side Sampling (GOSS)
        top_rate: float = 0.2,               # GOSS ratio of top large-gradient instances
        other_rate: float = 0.1,             # GOSS sampling ratio from small-gradient instances
        population_size: int = 60,           # Genetic population size per boosting round
        generations: int = 15,               # Number of evolutionary generations per tree
        max_nodes: int = 15,                 # Maximum node capacity per tree (D=3 => 2^(3+1)-1 = 15)
        oblique: bool = True,                # Enable oblique (w1*x1 + w2*x2 >= theta) splits
        subsample: float = 1.0,              # Row subsampling ratio (Stochastic Gradient Boosting)
        colsample_bytree: float = 1.0,       # Feature subsampling ratio per tree
        elitism_ratio: float = 0.1,          # Ratio of top elite individuals preserved without mutation
        mutation_rate: float = 0.08,         # Base genetic mutation probability
        gamma: float = 0.05,                 # Tree complexity penalty (L0 regularization on leaf count)
        lambda_reg: float = 1.0,             # L2 leaf weight regularization parameter
        cat_features: Optional[List[Union[int, str]]] = None, # Native categorical feature identifiers
        objective: Optional[Callable] = None, # Pluggable custom user objective function
        use_cuda: bool = True,               # Enable CUDA GPU acceleration with automatic CPU fallback
        random_state: Optional[int] = None,  # Seed for reproducibility
        verbose: bool = False                # Verbosity flag for training progress
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.booster = booster.lower()
        self.rate_drop = rate_drop
        self.skip_drop = skip_drop
        self.ordered_boosting = ordered_boosting
        self.goss = goss
        self.top_rate = top_rate
        self.other_rate = other_rate
        self.population_size = population_size
        self.generations = generations
        self.max_nodes = max_nodes
        self.oblique = oblique
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.elitism_ratio = elitism_ratio
        self.mutation_rate = mutation_rate
        self.gamma = gamma
        self.lambda_reg = lambda_reg
        self.cat_features = cat_features
        self.objective = objective
        self.use_cuda = use_cuda
        self.random_state = random_state
        self.verbose = verbose

    @abstractmethod
    def _init_loss_and_target(self, y: np.ndarray) -> Tuple[BaseLoss, np.ndarray, Any]:
        """
        Abstract factory method overridden by concrete subclasses (OCP).
        Initializes the loss function, preprocessed target array, and base prediction.
        """
        pass

    def _init_population(
        self, feature_indices: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> Dict[str, np.ndarray]:
        """
        Initializes genetic population in Structure of Arrays (SoA) layout.
        Builds complete binary tree topologies of depth D (K = 2^D - 1 internal nodes)
        with polar oblique hyperplane encodings w_k = [cos(phi_k), sin(phi_k)]^T.
        """
        shape = (self.population_size, self.max_nodes)
        if rng is None:
            rng = np.random.default_rng(self.random_state)
        n_feats = len(feature_indices)

        matrices = {
            'feature_matrix': np.full(shape, -1, dtype=np.int16),
            'threshold_matrix': (rng.standard_normal(shape) * 0.75).astype(np.float32),
            'left_child_matrix': np.full(shape, -1, dtype=np.int16),
            'right_child_matrix': np.full(shape, -1, dtype=np.int16),
            'leaf_weight_matrix': np.zeros(shape, dtype=np.float32),
            'nan_direction_matrix': rng.integers(0, 2, size=shape, dtype=np.int8),
            'smoothing_matrix': rng.uniform(0.5, 8.0, size=shape).astype(np.float32)
        }

        if self.oblique:
            matrices['feature_matrix_2'] = np.full(shape, -1, dtype=np.int16)
            matrices['weight_matrix_1'] = np.ones(shape, dtype=np.float32)
            matrices['weight_matrix_2'] = np.zeros(shape, dtype=np.float32)

        for i in range(self.population_size):
            # Diversify initial tree depths D in {1, 2, 3} within max_nodes capacity
            if self.max_nodes >= 15 and (i % 3 == 2):
                n_internal = 7  # Depth D = 3 (7 internal nodes, 8 leaves = 15 nodes)
            elif self.max_nodes >= 7 and (i % 3 == 1):
                n_internal = 3  # Depth D = 2 (3 internal nodes, 4 leaves = 7 nodes)
            else:
                n_internal = 1  # Depth D = 1 (1 internal node, 2 leaves = 3 nodes)

            for k in range(n_internal):
                left_c = 2 * k + 1
                right_c = 2 * k + 2
                if right_c >= self.max_nodes:
                    break

                f1_idx = int(rng.integers(0, n_feats))
                f1 = int(feature_indices[f1_idx])
                matrices['feature_matrix'][i, k] = f1
                matrices['left_child_matrix'][i, k] = left_c
                matrices['right_child_matrix'][i, k] = right_c

                if self.oblique and n_feats >= 2 and (rng.random() < 0.80):
                    f2_idx = int(rng.integers(0, n_feats))
                    if f2_idx == f1_idx:
                        f2_idx = (f1_idx + 1) % n_feats
                    f2 = int(feature_indices[f2_idx])
                    phi = float(rng.uniform(-np.pi, np.pi))
                    matrices['feature_matrix_2'][i, k] = f2
                    matrices['weight_matrix_1'][i, k] = np.cos(phi)
                    matrices['weight_matrix_2'][i, k] = np.sin(phi)

        return matrices

    def _apply_goss(self, gradients: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """
        Gradient-Based One-Side Sampling (GOSS):
        Ranks instances by gradient magnitude, keeps top `top_rate` instances,
        randomly samples `other_rate` from remainder, and applies scale factor.
        """
        n_samples = len(gradients)
        if gradients.ndim == 1:
            abs_grads = np.abs(gradients)
        else:
            abs_grads = np.max(np.abs(gradients), axis=1)

        sorted_idx = np.argsort(abs_grads)[::-1]
        n_top = max(2, int(self.top_rate * n_samples))
        n_other = max(2, int(self.other_rate * n_samples))

        top_indices = sorted_idx[:n_top]
        rest_indices = sorted_idx[n_top:]

        sample_size = min(len(rest_indices), n_other)
        sampled_indices = rng.choice(rest_indices, size=sample_size, replace=False)

        selected_indices = np.concatenate([top_indices, sampled_indices])
        weights = np.ones(len(selected_indices), dtype=np.float32)

        weight_scale = float(1.0 - self.top_rate) / float(self.other_rate)
        weights[len(top_indices):] = weight_scale

        return selected_indices, weights

    def _fit_ensemble(
        self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray,
        eval_set: Optional[Tuple[Any, Any]] = None,
        early_stopping_rounds: Optional[int] = None
    ):
        """
        Coordinates the gradient boosting loop, genetic population evolution,
        multi-class dispatch, DART dropout, GOSS sampling, and CatBoost statistics.
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
            rng = np.random.default_rng(self.random_state)
        else:
            rng = np.random.default_rng()

        # 1. Initialize Loss and Target
        loss_fn, y_processed, base_pred = self._init_loss_and_target(y)
        self.loss_fn_ = loss_fn
        self.base_pred_ = base_pred
        self.is_multiclass_ = getattr(self, 'is_multiclass_', False)
        self.n_classes_ = getattr(self, 'n_classes_', 2)

        # 2. CatBoost-style Native Categorical Support & Ordered Target Encoding
        self.encoder_ = EvoTargetEncoder(categorical_features=self.cat_features, scale_numeric=True)
        # For multi-class, encode against target indices
        enc_target = y_processed if not self.is_multiclass_ else y_processed.astype(np.float32)
        X_enc, target_sums, counts = self.encoder_.fit_transform(X, enc_target, random_state=self.random_state)
        self.prior_ = np.float32(self.encoder_.prior)
        self.cat_indices_arr_ = np.array(self.encoder_.categorical_indices_, dtype=np.int32)
        self.feature_names_in_ = self.encoder_.feature_names_
        self.n_features_in_ = X_enc.shape[1]

        n_samples, n_features = X_enc.shape

        # 3. Validation Set Setup
        has_eval = eval_set is not None
        if has_eval:
            X_val_raw, y_val_raw = eval_set
            if hasattr(self, 'classes_'):
                if self.is_multiclass_:
                    class_to_idx = {c: i for i, c in enumerate(self.classes_)}
                    y_val_processed = np.array([class_to_idx.get(val, 0) for val in y_val_raw], dtype=np.int64)
                else:
                    y_val_processed = np.where(np.asarray(y_val_raw) == self.classes_[1], 1.0, 0.0).astype(np.float32)
            else:
                y_val_processed = np.asarray(y_val_raw, dtype=np.float32)
            X_val_enc, val_tsums, val_counts = self.encoder_.transform(X_val_raw)
            val_tree_preds_ = []

        # 4. Initialize Execution Engine (CUDA GPU or Multi-Core CPU Fallback)
        self.cuda_engine_ = EvoCudaEngine(
            X_enc, target_sums, counts, self.prior_, self.cat_indices_arr_,
            use_cuda=self.use_cuda
        )

        self.trees_ = []
        self.tree_weights_ = []
        self.train_loss_history_ = []
        self.val_loss_history_ = []

        past_train_preds = []
        best_val_loss = np.inf
        no_improvement_count = 0
        best_iteration = 0

        # Margin shapes: (N,) for binary/regression, (N, K) for multiclass
        n_channels = self.n_classes_ if self.is_multiclass_ else 1

        if self.verbose:
            task_str = f"Multi-Class ({self.n_classes_} classes)" if self.is_multiclass_ else "Binary/Regression"
            mode_str = "Oblique (Bivariate Linear)" if self.oblique else "Axis-Aligned"
            booster_str = f"{self.booster.upper()}" + (" (GOSS)" if self.goss else "")
            print(f"[EvoBoost] Training Initiated | Task: {task_str} | Booster: {booster_str} | Mode: {mode_str} | Estimators: {self.n_estimators}")

        # --- SEQUENTIAL GRADIENT BOOSTING LOOP ---
        for round_idx in range(self.n_estimators):
            # A. DART (Tree Dropout)
            dropped_indices = []
            if self.booster == "dart" and len(self.trees_) > 0:
                if rng.random() >= self.skip_drop:
                    n_blocks = len(self.trees_) // n_channels
                    for b_i in range(n_blocks):
                        if rng.random() < self.rate_drop:
                            for ch in range(n_channels):
                                dropped_indices.append(b_i * n_channels + ch)
                    if len(dropped_indices) == 0:
                        rand_b = int(rng.integers(0, n_blocks))
                        for ch in range(n_channels):
                            dropped_indices.append(rand_b * n_channels + ch)

            k_dropped = len(dropped_indices) // n_channels

            # B. Current Sub-Ensemble Prediction F(x)
            if self.is_multiclass_:
                f_current = np.zeros((n_samples, self.n_classes_), dtype=np.float32) + self.base_pred_
                for t_i in range(len(self.trees_)):
                    if t_i not in dropped_indices:
                        ch = self.trees_[t_i]['class_idx']
                        f_current[:, ch] += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]
            else:
                f_current = np.full(n_samples, self.base_pred_, dtype=np.float32)
                for t_i in range(len(self.trees_)):
                    if t_i not in dropped_indices:
                        f_current += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]

            # C. Compute 1st and 2nd Order Loss Derivatives
            all_gradients = self.loss_fn_.gradient(y_processed, f_current)
            all_hessians = self.loss_fn_.hessian(y_processed, f_current)

            # Iterate through channels (classes) for current round
            for ch in range(n_channels):
                if self.is_multiclass_:
                    gradients = all_gradients[:, ch]
                    hessians = all_hessians[:, ch]
                else:
                    gradients = all_gradients
                    hessians = all_hessians

                # D. Subsampling (GOSS, Ordered Boosting, or Uniform Stochastic Subsampling)
                sample_weights = None
                if self.goss and n_samples > 20:
                    row_indices, sample_weights = self._apply_goss(gradients, rng)
                elif self.ordered_boosting and n_samples > 10:
                    perm = rng.permutation(n_samples)
                    cutoff = int(rng.integers(max(10, n_samples // 2), n_samples + 1))
                    row_indices = perm[:cutoff]
                elif self.subsample < 1.0:
                    sub_size = max(10, int(n_samples * self.subsample))
                    row_indices = rng.choice(n_samples, size=sub_size, replace=False)
                else:
                    row_indices = np.arange(n_samples)

                if self.colsample_bytree < 1.0:
                    col_size = max(1, int(n_features * self.colsample_bytree))
                    col_indices = rng.choice(n_features, size=col_size, replace=False)
                else:
                    col_indices = np.arange(n_features)

                X_sub = X_enc[row_indices]
                tsum_sub = target_sums[row_indices]
                cnt_sub = counts[row_indices]
                grad_sub = gradients[row_indices]
                hess_sub = hessians[row_indices]

                # E. Initialize Genetic Population
                matrices = self._init_population(col_indices, rng=rng)
                crossover = SoAMatrixCrossover()
                mutations = [
                    ThresholdGaussianMutation(mutation_rate=self.mutation_rate),
                    ObliqueToggleMutation(mutation_rate=self.mutation_rate, n_features=n_features, feature_indices=col_indices),
                    NaNBitFlipMutation(mutation_rate=self.mutation_rate),
                    NodeSplitMutation(mutation_rate=self.mutation_rate, max_nodes=self.max_nodes, n_features=n_features, feature_indices=col_indices)
                ]
                if self.oblique:
                    mutations.append(WeightGaussianMutation(mutation_rate=self.mutation_rate))

                evolver = PopulationEvolver(
                    matrices=matrices, evaluator=None,
                    mutations=mutations, crossover=crossover,
                    cuda_engine=self.cuda_engine_,
                    elitism_ratio=self.elitism_ratio
                )

                best_fitness = -np.inf
                best_tree_snapshot = None

                # F. Evolutionary Generations Loop
                for gen in range(self.generations):
                    progress = gen / max(1, self.generations - 1)
                    curr_mut = self.mutation_rate * (1.0 - 0.7 * progress)
                    for op in mutations:
                        if hasattr(op, 'mutation_rate'):
                            op.mutation_rate = curr_mut

                    fitness_scores = evolver.evaluate_population_gradients(
                        X_sub, tsum_sub, cnt_sub, self.prior_, self.cat_indices_arr_,
                        grad_sub, hess_sub, self.gamma, self.lambda_reg,
                        sample_weights=sample_weights
                    )

                    gen_best = int(np.argmax(fitness_scores))
                    if fitness_scores[gen_best] > best_fitness or best_tree_snapshot is None:
                        best_fitness = float(fitness_scores[gen_best])
                        best_tree_snapshot = {k: matrices[k][gen_best].copy() for k in matrices}

                    if gen < self.generations - 1:
                        evolver.evolve_generation(fitness_scores)

                winning_tree = best_tree_snapshot
                winning_tree['class_idx'] = ch
                self.trees_.append(winning_tree)

                f2_val = winning_tree['feature_matrix_2'].reshape(1, -1) if self.oblique else None
                w1_val = winning_tree['weight_matrix_1'].reshape(1, -1) if self.oblique else None
                w2_val = winning_tree['weight_matrix_2'].reshape(1, -1) if self.oblique else None

                tree_pred = predict_tree_cpu(
                    X_enc, 0,
                    winning_tree['feature_matrix'].reshape(1, -1),
                    winning_tree['threshold_matrix'].reshape(1, -1),
                    winning_tree['left_child_matrix'].reshape(1, -1),
                    winning_tree['right_child_matrix'].reshape(1, -1),
                    winning_tree['leaf_weight_matrix'].reshape(1, -1),
                    winning_tree['nan_direction_matrix'].reshape(1, -1),
                    target_sums, counts,
                    winning_tree['smoothing_matrix'].reshape(1, -1),
                    self.prior_, self.cat_indices_arr_,
                    feature_matrix_2=f2_val,
                    weight_matrix_1=w1_val,
                    weight_matrix_2=w2_val
                )
                past_train_preds.append(tree_pred)

                if has_eval:
                    val_pred = predict_tree_cpu(
                        X_val_enc, 0,
                        winning_tree['feature_matrix'].reshape(1, -1),
                        winning_tree['threshold_matrix'].reshape(1, -1),
                        winning_tree['left_child_matrix'].reshape(1, -1),
                        winning_tree['right_child_matrix'].reshape(1, -1),
                        winning_tree['leaf_weight_matrix'].reshape(1, -1),
                        winning_tree['nan_direction_matrix'].reshape(1, -1),
                        val_tsums, val_counts,
                        winning_tree['smoothing_matrix'].reshape(1, -1),
                        self.prior_, self.cat_indices_arr_,
                        feature_matrix_2=f2_val,
                        weight_matrix_1=w1_val,
                        weight_matrix_2=w2_val
                    )
                    val_tree_preds_.append(val_pred)

                # G. DART Scaling
                if self.booster == "dart" and k_dropped > 0:
                    scale_factor = float(k_dropped) / (k_dropped + 1.0)
                    for d_idx in dropped_indices:
                        self.tree_weights_[d_idx] *= scale_factor
                    new_weight = 1.0 / (k_dropped + 1.0)
                    self.tree_weights_.append(new_weight)
                else:
                    self.tree_weights_.append(1.0)

            # Evaluate training loss after full round (all channels)
            if self.is_multiclass_:
                f_full = np.zeros((n_samples, self.n_classes_), dtype=np.float32) + self.base_pred_
                for t_i in range(len(self.trees_)):
                    ch = self.trees_[t_i]['class_idx']
                    f_full[:, ch] += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]
            else:
                f_full = np.full(n_samples, self.base_pred_, dtype=np.float32)
                for t_i in range(len(self.trees_)):
                    f_full += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]

            train_loss = self.loss_fn_.loss(y_processed, f_full)
            self.train_loss_history_.append(train_loss)

            # Evaluate validation loss and check early stopping if eval_set is provided
            val_str = ""
            if has_eval:
                n_val = X_val_enc.shape[0]
                if self.is_multiclass_:
                    f_val = np.zeros((n_val, self.n_classes_), dtype=np.float32) + self.base_pred_
                    for t_i in range(len(self.trees_)):
                        ch = self.trees_[t_i]['class_idx']
                        f_val[:, ch] += self.learning_rate * self.tree_weights_[t_i] * val_tree_preds_[t_i]
                else:
                    f_val = np.full(n_val, self.base_pred_, dtype=np.float32)
                    for t_i in range(len(self.trees_)):
                        f_val += self.learning_rate * self.tree_weights_[t_i] * val_tree_preds_[t_i]

                val_loss = self.loss_fn_.loss(y_val_processed, f_val)
                self.val_loss_history_.append(val_loss)
                val_str = f" | ValLoss: {val_loss:.4f}"

                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_iteration = round_idx + 1
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1

            if self.verbose and ((round_idx + 1) % max(1, self.n_estimators // 5) == 0 or round_idx == 0):
                dart_str = f" [Dropped: {k_dropped}]" if self.booster == "dart" and k_dropped > 0 else ""
                print(f"  [Round {round_idx+1:02d}/{self.n_estimators:02d}]{dart_str} TrainLoss: {train_loss:.4f}{val_str} | Fitness: {best_fitness:.4f}")

            if has_eval and early_stopping_rounds is not None and no_improvement_count >= early_stopping_rounds:
                keep_trees = max(n_channels, best_iteration * n_channels)
                self.trees_ = self.trees_[:keep_trees]
                self.tree_weights_ = self.tree_weights_[:keep_trees]
                self.best_iteration_ = best_iteration
                if self.verbose:
                    print(f"  [Early Stopping] Triggered at round {round_idx+1}. Restored best round {best_iteration} (ValLoss: {best_val_loss:.4f}).")
                break

        self.is_fitted_ = True
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """
        Oblique Structural Gain-based Feature Importance (Eq. 3.24).
        Traverses reachable internal decision nodes and distributes each node's
        subtree leaf weight magnitude proportionally across directional squared weights (w1^2, w2^2).
        """
        check_is_fitted(self, 'is_fitted_')
        importances = np.zeros(self.n_features_in_, dtype=np.float64)

        for t_idx, tree in enumerate(self.trees_):
            tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
            f1_mat = tree['feature_matrix']
            l_mat = tree['left_child_matrix']
            r_mat = tree['right_child_matrix']
            leaf_w = tree['leaf_weight_matrix']
            max_n = len(f1_mat)
            has_oblique = 'feature_matrix_2' in tree

            if has_oblique:
                f2_mat = tree['feature_matrix_2']
                w1_mat = tree['weight_matrix_1']
                w2_mat = tree['weight_matrix_2']

            def _subtree_leaf_impact(u: int) -> float:
                if u < 0 or u >= max_n:
                    return 0.0
                if f1_mat[u] == -1:
                    return float(np.abs(leaf_w[u]))
                lc = int(l_mat[u]) if l_mat[u] > 0 else (2 * u + 1)
                rc = int(r_mat[u]) if r_mat[u] > 0 else (2 * u + 2)
                return _subtree_leaf_impact(lc) + _subtree_leaf_impact(rc)

            # Traverse reachable internal nodes from root (index 0)
            queue = [0]
            while queue:
                node_idx = queue.pop(0)
                if node_idx < 0 or node_idx >= max_n:
                    continue
                f1 = int(f1_mat[node_idx])
                if f1 == -1:
                    continue

                lc = int(l_mat[node_idx]) if l_mat[node_idx] > 0 else (2 * node_idx + 1)
                rc = int(r_mat[node_idx]) if r_mat[node_idx] > 0 else (2 * node_idx + 2)
                if lc < max_n:
                    queue.append(lc)
                if rc < max_n:
                    queue.append(rc)

                if 0 <= f1 < self.n_features_in_:
                    impact = (_subtree_leaf_impact(node_idx) + 1e-4) * tw
                    if has_oblique and f2_mat[node_idx] >= 0:
                        f2 = int(f2_mat[node_idx])
                        w1 = float(w1_mat[node_idx])
                        w2 = float(w2_mat[node_idx])
                        total_w = w1 * w1 + w2 * w2 + 1e-12
                        importances[f1] += impact * (w1 * w1 / total_w)
                        if 0 <= f2 < self.n_features_in_:
                            importances[f2] += impact * (w2 * w2 / total_w)
                    else:
                        importances[f1] += impact

        total = np.sum(importances)
        if total > 0:
            importances /= total

        return importances

    def predict_raw(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Computes raw ensemble margin predictions:
        - Continuous (N,) for regression
        - Margin log-odds (N,) for binary classification
        - Logit vector (N, K) for multi-class classification
        """
        check_is_fitted(self, 'is_fitted_')
        X_enc, target_sums, counts = self.encoder_.transform(X)
        n_samples = X_enc.shape[0]

        if getattr(self, 'is_multiclass_', False):
            raw_pred = np.zeros((n_samples, self.n_classes_), dtype=np.float32) + self.base_pred_
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                ch = tree.get('class_idx', 0)
                f2_val = tree['feature_matrix_2'].reshape(1, -1) if self.oblique else None
                w1_val = tree['weight_matrix_1'].reshape(1, -1) if self.oblique else None
                w2_val = tree['weight_matrix_2'].reshape(1, -1) if self.oblique else None

                tree_out = predict_tree_cpu(
                    X_enc, 0,
                    tree['feature_matrix'].reshape(1, -1),
                    tree['threshold_matrix'].reshape(1, -1),
                    tree['left_child_matrix'].reshape(1, -1),
                    tree['right_child_matrix'].reshape(1, -1),
                    tree['leaf_weight_matrix'].reshape(1, -1),
                    tree['nan_direction_matrix'].reshape(1, -1),
                    target_sums, counts,
                    tree['smoothing_matrix'].reshape(1, -1),
                    self.prior_, self.cat_indices_arr_,
                    feature_matrix_2=f2_val,
                    weight_matrix_1=w1_val,
                    weight_matrix_2=w2_val
                )
                raw_pred[:, ch] += self.learning_rate * tw * tree_out
            return raw_pred

        else:
            raw_pred = np.full(n_samples, self.base_pred_, dtype=np.float32)
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                f2_val = tree['feature_matrix_2'].reshape(1, -1) if self.oblique else None
                w1_val = tree['weight_matrix_1'].reshape(1, -1) if self.oblique else None
                w2_val = tree['weight_matrix_2'].reshape(1, -1) if self.oblique else None

                tree_out = predict_tree_cpu(
                    X_enc, 0,
                    tree['feature_matrix'].reshape(1, -1),
                    tree['threshold_matrix'].reshape(1, -1),
                    tree['left_child_matrix'].reshape(1, -1),
                    tree['right_child_matrix'].reshape(1, -1),
                    tree['leaf_weight_matrix'].reshape(1, -1),
                    tree['nan_direction_matrix'].reshape(1, -1),
                    target_sums, counts,
                    tree['smoothing_matrix'].reshape(1, -1),
                    self.prior_, self.cat_indices_arr_,
                    feature_matrix_2=f2_val,
                    weight_matrix_1=w1_val,
                    weight_matrix_2=w2_val
                )
                raw_pred += self.learning_rate * tw * tree_out
            return raw_pred

    def to_c_code(self, filepath: str, function_name: str = "evoboost_predict") -> str:
        """
        Exports trained ensemble to standalone, zero-dependency ANSI C99 code.
        Can be compiled via GCC/Clang (`gcc -O3 -shared -o model.so model.c`) or embedded
        directly into C/C++, microcontrollers, or low-latency production pipelines.
        """
        check_is_fitted(self, 'is_fitted_')

        is_mc = getattr(self, 'is_multiclass_', False)
        n_classes = getattr(self, 'n_classes_', 2)
        n_feats = self.n_features_in_
        is_classifier = isinstance(self, ClassifierMixin)

        def _generate_node_c(tree, node_idx, indent="    "):
            f1 = tree['feature_matrix'][node_idx]
            if f1 == -1 or (tree['left_child_matrix'][node_idx] == -1 and tree['right_child_matrix'][node_idx] == -1):
                leaf_w = tree['leaf_weight_matrix'][node_idx]
                return f"{indent}return {leaf_w:.8f}f;\n"

            thresh = tree['threshold_matrix'][node_idx]
            nan_dir = tree['nan_direction_matrix'][node_idx]
            left_c = tree['left_child_matrix'][node_idx]
            right_c = tree['right_child_matrix'][node_idx]
            has_oblique = 'feature_matrix_2' in tree and tree['feature_matrix_2'][node_idx] >= 0

            if has_oblique:
                f2 = tree['feature_matrix_2'][node_idx]
                w1 = tree['weight_matrix_1'][node_idx]
                w2 = tree['weight_matrix_2'][node_idx]
                val_expr = f"({w1:.8f}f * x[{f1}] + {w2:.8f}f * x[{f2}])"
            else:
                val_expr = f"x[{f1}]"

            nan_check = f"(isnan(val) ? {nan_dir} : (val >= {thresh:.8f}f))"
            code = f"{indent}{{\n"
            code += f"{indent}    float val = {val_expr};\n"
            code += f"{indent}    if ({nan_check}) {{\n"
            code += _generate_node_c(tree, right_c, indent + "        ")
            code += f"{indent}    }} else {{\n"
            code += _generate_node_c(tree, left_c, indent + "        ")
            code += f"{indent}    }}\n"
            code += f"{indent}}}\n"
            return code

        c_lines = []
        c_lines.append("/* Auto-generated by EvoBoost Standalone C-Code Exporter */")
        c_lines.append("#include <math.h>")
        c_lines.append("#include <stdlib.h>")
        c_lines.append("#include <stdio.h>\n")
        c_lines.append(f"#define EVO_N_FEATURES {n_feats}")
        if is_mc:
            c_lines.append(f"#define EVO_N_CLASSES {n_classes}")
        c_lines.append(f"#define EVO_N_TREES {len(self.trees_)}\n")

        # Feature normalization parameters
        c_lines.append("static const float EVO_MEANS[EVO_N_FEATURES] = {")
        means_str = ", ".join(f"{self.encoder_.numeric_means_.get(i, 0.0):.6f}f" for i in range(n_feats))
        c_lines.append(f"    {means_str}\n}};")

        c_lines.append("static const float EVO_STDS[EVO_N_FEATURES] = {")
        stds_str = ", ".join(f"{self.encoder_.numeric_stds_.get(i, 1.0):.6f}f" for i in range(n_feats))
        c_lines.append(f"    {stds_str}\n}};\n")

        # Tree functions
        for t_idx, tree in enumerate(self.trees_):
            c_lines.append(f"static inline float eval_tree_{t_idx}(const float* x) {{")
            c_lines.append(_generate_node_c(tree, 0, "    "))
            c_lines.append("}\n")

        # Main inference entry point
        if is_mc:
            c_lines.append(f"void {function_name}(const float* x_raw, float* out_probabilities) {{")
            c_lines.append("    float x[EVO_N_FEATURES];")
            c_lines.append("    for (int i = 0; i < EVO_N_FEATURES; i++) {")
            c_lines.append("        x[i] = (x_raw[i] - EVO_MEANS[i]) / EVO_STDS[i];")
            c_lines.append("    }")
            c_lines.append(f"    float logits[EVO_N_CLASSES] = {{0.0f}};")
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                ch = tree.get('class_idx', 0)
                c_lines.append(f"    logits[{ch}] += {self.learning_rate:.6f}f * {tw:.6f}f * eval_tree_{t_idx}(x);")

            # Softmax
            c_lines.append("    float max_logit = logits[0];")
            c_lines.append("    for (int c = 1; c < EVO_N_CLASSES; c++) {")
            c_lines.append("        if (logits[c] > max_logit) max_logit = logits[c];")
            c_lines.append("    }")
            c_lines.append("    float sum_exp = 0.0f;")
            c_lines.append("    for (int c = 0; c < EVO_N_CLASSES; c++) {")
            c_lines.append("        out_probabilities[c] = expf(logits[c] - max_logit);")
            c_lines.append("        sum_exp += out_probabilities[c];")
            c_lines.append("    }")
            c_lines.append("    for (int c = 0; c < EVO_N_CLASSES; c++) {")
            c_lines.append("        out_probabilities[c] /= sum_exp;")
            c_lines.append("    }")
            c_lines.append("}\n")

        elif is_classifier:
            c_lines.append(f"void {function_name}(const float* x_raw, float* out_probabilities) {{")
            c_lines.append("    float x[EVO_N_FEATURES];")
            c_lines.append("    for (int i = 0; i < EVO_N_FEATURES; i++) {")
            c_lines.append("        x[i] = (x_raw[i] - EVO_MEANS[i]) / EVO_STDS[i];")
            c_lines.append("    }")
            c_lines.append(f"    float margin = {float(self.base_pred_):.8f}f;")
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                c_lines.append(f"    margin += {self.learning_rate:.6f}f * {tw:.6f}f * eval_tree_{t_idx}(x);")
            c_lines.append("    float p = 1.0f / (1.0f + expf(-margin));")
            c_lines.append("    out_probabilities[0] = 1.0f - p;")
            c_lines.append("    out_probabilities[1] = p;")
            c_lines.append("}\n")

        else:
            c_lines.append(f"float {function_name}(const float* x_raw) {{")
            c_lines.append("    float x[EVO_N_FEATURES];")
            c_lines.append("    for (int i = 0; i < EVO_N_FEATURES; i++) {")
            c_lines.append("        x[i] = (x_raw[i] - EVO_MEANS[i]) / EVO_STDS[i];")
            c_lines.append("    }")
            c_lines.append(f"    float pred = {float(self.base_pred_):.8f}f;")
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                c_lines.append(f"    pred += {self.learning_rate:.6f}f * {tw:.6f}f * eval_tree_{t_idx}(x);")
            c_lines.append("    return pred;")
            c_lines.append("}\n")

        full_c_code = "\n".join(c_lines)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_c_code)

        return full_c_code


# =====================================================================
# 2. EVOBOOST CLASSIFIER (BINARY & MULTI-CLASS CLASSIFICATION)
# =====================================================================
class EvoBoostClassifier(BaseEvoBoost, ClassifierMixin):
    """
    EvoBoost Classifier supporting Binary and Multi-Class classification.
    - Binary: Sigmoid link with Binary Cross-Entropy.
    - Multi-Class (K >= 3): Vectorized Softmax Cross-Entropy with K tree channels.
    """

    def _init_loss_and_target(self, y: np.ndarray) -> Tuple[BaseLoss, np.ndarray, Any]:
        self.classes_ = unique_labels(y)
        n_classes = len(self.classes_)

        if self.objective is not None:
            self.is_multiclass_ = False
            loss_fn = CustomObjectiveLoss(self.objective)
            y_arr = np.asarray(y, dtype=np.float32)
            base_pred = 0.0
            return loss_fn, y_arr, base_pred

        if n_classes == 2:
            self.is_multiclass_ = False
            self.n_classes_ = 2
            y_binary = np.where(y == self.classes_[1], 1.0, 0.0).astype(np.float32)
            p_mean = np.clip(np.mean(y_binary), 1e-4, 1.0 - 1e-4)
            base_pred = float(np.log(p_mean / (1.0 - p_mean)))
            loss_fn = BinaryCrossEntropyLoss()
            return loss_fn, y_binary, base_pred

        elif n_classes >= 3:
            self.is_multiclass_ = True
            self.n_classes_ = n_classes
            class_to_idx = {c: i for i, c in enumerate(self.classes_)}
            y_indices = np.array([class_to_idx[val] for val in y], dtype=np.int64)
            base_pred = np.zeros(self.n_classes_, dtype=np.float32)
            loss_fn = SoftmaxCrossEntropyLoss(self.n_classes_)
            return loss_fn, y_indices, base_pred

        else:
            raise ValueError(f"Target contains less than 2 classes: {self.classes_}")

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray,
            eval_set: Optional[Tuple[Any, Any]] = None,
            early_stopping_rounds: Optional[int] = None):
        """
        Fits the classification ensemble (Binary or Multi-Class).
        """
        return self._fit_ensemble(X, y, eval_set=eval_set, early_stopping_rounds=early_stopping_rounds)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predicts class probabilities for input samples:
        - Binary: returns (N, 2) array [P(y=0), P(y=1)]
        - Multi-class: returns (N, K) array of Softmax probabilities
        """
        raw_pred = self.predict_raw(X)
        if self.is_multiclass_:
            return self.loss_fn_.transform_raw(raw_pred)
        else:
            p1 = self.loss_fn_.transform_raw(raw_pred)
            p0 = 1.0 - p1
            return np.column_stack([p0, p1])

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predicts class labels for input samples.
        """
        probs = self.predict_proba(X)
        class_indices = np.argmax(probs, axis=1)
        return self.classes_[class_indices]


# =====================================================================
# 3. EVOBOOST REGRESSOR (CONTINUOUS REGRESSION)
# =====================================================================
class EvoBoostRegressor(BaseEvoBoost, RegressorMixin):
    """
    EvoBoost Continuous Regressor.
    Implements Scikit-Learn RegressorMixin with Squared Error Loss (MSE)
    or pluggable user-defined custom objectives.
    """

    def _init_loss_and_target(self, y: np.ndarray) -> Tuple[BaseLoss, np.ndarray, Any]:
        y_continuous = np.asarray(y, dtype=np.float32)
        if self.objective is not None:
            loss_fn = CustomObjectiveLoss(self.objective)
            base_pred = 0.0
        else:
            loss_fn = SquaredErrorLoss()
            base_pred = float(np.mean(y_continuous))
        return loss_fn, y_continuous, base_pred

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray,
            eval_set: Optional[Tuple[Any, Any]] = None,
            early_stopping_rounds: Optional[int] = None):
        """
        Fits the continuous regression ensemble.
        """
        return self._fit_ensemble(X, y, eval_set=eval_set, early_stopping_rounds=early_stopping_rounds)

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predicts continuous numeric values for input samples.
        """
        return self.predict_raw(X)
