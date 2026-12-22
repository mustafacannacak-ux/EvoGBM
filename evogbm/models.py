"""
EvoGBM: Evolutionary Gradient Boosted Oblique Decision Trees
==============================================================

High-performance gradient boosted ensemble combining second-order Taylor
closed-form leaf optimization with global evolutionary search over bivariate
oblique split hyperplanes (w1*x1 + w2*x2 >= theta) encoded in contiguous
Structure of Arrays (SoA) blocks.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets, unique_labels
from sklearn.utils.validation import (
    _check_sample_weight,
    check_array,
    check_consistent_length,
    check_is_fitted,
    column_or_1d,
    validate_data,
)

from .core._encoder import EvoTargetEncoder
from .core._evolver import PopulationEvolver
from .core._genetics import (
    NaNBitFlipMutation,
    NodeSplitMutation,
    ObliqueToggleMutation,
    SmoothingGaussianMutation,
    SoAMatrixCrossover,
    ThresholdGaussianMutation,
    WeightGaussianMutation,
    jit_init_population,
    predict_ensemble_cpu,
    predict_tree_cpu,
    seed_numba_rng,
)
from .core._metrics import (
    BaseLoss,
    BinaryCrossEntropyLoss,
    CustomObjectiveLoss,
    SoftmaxCrossEntropyLoss,
    SquaredErrorLoss,
)


# =====================================================================
# 1. ABSTRACT BASE MODEL (BASE ESTIMATOR - OOP & SOLID)
# =====================================================================
class BaseEvoGBM(BaseEstimator, ABC):
    """
    Abstract base class encapsulating ensemble training lifecycle,
    bilevel evolutionary-analytic search, inference, and C99 export.
    """

    def __init__(
        self,
        n_estimators: int = 30,
        learning_rate: float = 0.15,
        booster: str = "gbtree",             # "gbtree" (standard) or "dart" (dropout boosting)
        rate_drop: float = 0.1,              # DART tree dropout rate
        skip_drop: float = 0.5,              # DART probability of skipping dropout step
        prefix_subsampling: bool = False,    # Permutation-prefix stochastic subsampling per round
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
        gamma: float = 0.05,                 # Tree complexity penalty (leaf-count cost-complexity penalty)
        lambda_reg: float = 1.0,             # L2 leaf weight regularization parameter
        cat_features: Optional[List[Union[int, str]]] = None,  # Native categorical feature identifiers
        objective: Optional[Callable] = None,  # Pluggable custom user objective function
        tournament_size: int = 3,            # Tournament selection pool size k_tour
        angle_mutation_scale: float = 0.15,  # Gaussian perturbation std for polar angle phi_k (rad)
        threshold_mutation_scale: float = 0.10,  # Gaussian perturbation std for threshold theta_k
        smoothing_mutation_scale: float = 0.50,  # Gaussian perturbation std for categorical alpha_k
        smoothing_bounds: Tuple[float, float] = (0.5, 8.0),  # Bounds for per-node categorical alpha_k
        prune_prob: float = 0.50,            # Probability of prune vs split in structural mutation
        random_state: Optional[int] = None,  # Seed for reproducibility
        verbose: bool = False,               # Verbosity flag for training progress
    ):
        """Initialize an EvoGBM estimator.

        Parameters
        ----------
        n_estimators : int, default=30
            Number of outer boosting rounds (`M`).
        learning_rate : float, default=0.15
            Shrinkage factor applied to each evolved tree's contribution.
        booster : {"gbtree", "dart"}, default="gbtree"
            Boosting strategy: standard additive boosting (`"gbtree"`) or
            stochastic tree dropout (`"dart"`).
        rate_drop : float, default=0.1
            Fraction of previously fitted trees dropped per DART step.
        skip_drop : float, default=0.5
            Probability of skipping dropout during a DART round.
        prefix_subsampling : bool, default=False
            Enable random permutation-prefix row subsampling per round
            (randomly draws a prefix of size in `[n/2, n]`).
        goss : bool, default=False
            Enable Gradient-Based One-Side Sampling (GOSS).
        top_rate : float, default=0.2
            Fraction of largest-gradient samples retained when `goss=True`.
        other_rate : float, default=0.1
            Fraction of small-gradient samples retained when `goss=True`.
        population_size : int, default=60
            Number of candidate chromosomes evaluated per boosting round.
        generations : int, default=15
            Number of inner evolutionary generations per boosting round.
        max_nodes : int, default=15
            Fixed Structure-of-Arrays (SoA) node slot capacity per tree
            (`15` gives max depth 3 / 8 leaves; `25` gives up to depth 4).
        oblique : bool, default=True
            If `True`, evolve unit-circle bivariate oblique splits.
            If `False`, restrict splits to axis-aligned cuts.
        subsample : float, default=1.0
            Row subsampling ratio per boosting round.
        colsample_bytree : float, default=1.0
            Feature subsampling ratio per tree.
        elitism_ratio : float, default=0.1
            Fraction of top-fitness chromosomes copied unchanged to the next
            generation.
        mutation_rate : float, default=0.08
            Base mutation probability applied to offspring nodes.
        gamma : float, default=0.05
            Leaf-count complexity penalty suppressing tree bloat.
        lambda_reg : float, default=1.0
            L2 regularization weight in the closed-form leaf solver.
        cat_features : list of (int or str) or None, default=None
            Explicit categorical column indices or DataFrame names.
            Auto-detected when `None`.
        objective : callable or None, default=None
            Optional custom objective `objective(y_true, y_pred) -> (grad, hess)`.
            For `EvoGBMClassifier`, custom objectives support binary tasks (2 classes) only.
        tournament_size : int, default=3
            Pool size for tournament parent selection.
        angle_mutation_scale : float, default=0.15
            Gaussian standard deviation (radians) for polar-angle mutations.
        threshold_mutation_scale : float, default=0.10
            Gaussian standard deviation for split-threshold mutations.
        smoothing_mutation_scale : float, default=0.50
            Gaussian standard deviation for categorical smoothing mutations.
        smoothing_bounds : tuple of (float, float), default=(0.5, 8.0)
            Lower and upper bounds for per-node categorical smoothing.
        prune_prob : float, default=0.50
            Probability of pruning rather than expanding in structural mutation.
        random_state : int or None, default=None
            Seed for bit-exact deterministic NumPy and Numba RNG execution.
        verbose : bool, default=False
            Print per-round training progress when `True`.
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.booster = booster
        self.rate_drop = rate_drop
        self.skip_drop = skip_drop
        self.prefix_subsampling = prefix_subsampling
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
        self.tournament_size = tournament_size
        self.angle_mutation_scale = angle_mutation_scale
        self.threshold_mutation_scale = threshold_mutation_scale
        self.smoothing_mutation_scale = smoothing_mutation_scale
        self.smoothing_bounds = smoothing_bounds
        self.prune_prob = prune_prob
        self.random_state = random_state
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = False
        return tags

    def _validate_X_input(self, X: Union[pd.DataFrame, np.ndarray], reset: bool):
        """Validate 2D feature matrix via sklearn `validate_data` while preserving DataFrames."""
        X_checked = validate_data(
            self,
            X,
            reset=reset,
            dtype=None,
            ensure_all_finite=False,
            accept_sparse=False,
        )
        if np.iscomplexobj(X_checked):
            raise ValueError("Complex data not supported")
        if isinstance(X, pd.DataFrame):
            return X
        return X_checked

    def _validate_y_input(self, y: Any, n_samples: int, is_classifier: bool) -> np.ndarray:
        """Validate 1D target array, converting Python lists and rejecting NaN/inf/complex values."""
        if y is None:
            raise ValueError("This estimator requires y to be passed, but the target y is None.")
        y_arr = column_or_1d(y, warn=True)
        if np.iscomplexobj(y_arr):
            raise ValueError("Complex data not supported")
        check_consistent_length(np.empty(n_samples), y_arr)

        if is_classifier:
            if np.any(pd.isna(y_arr)):
                raise ValueError("Input y contains NaN.")
            if np.issubdtype(y_arr.dtype, np.number) and not np.all(np.isfinite(y_arr)):
                raise ValueError("Input y contains infinity or a value too large for dtype.")
            if y_arr.dtype == object:
                for v in y_arr:
                    if isinstance(v, (complex, np.complexfloating)):
                        raise ValueError("Complex data not supported")
                    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                        raise ValueError("Input y contains infinity or a value too large for dtype.")
            check_classification_targets(y_arr)
            return y_arr

        y_arr = check_array(y_arr, ensure_2d=False, dtype=np.float64, ensure_all_finite=True)
        return y_arr

    @abstractmethod
    def _init_loss_and_target(
        self, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> Tuple[BaseLoss, np.ndarray, Any]:
        """Initializes loss function, preprocessed targets, and base prediction."""
        pass

    def _init_population(
        self, feature_indices: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> Dict[str, np.ndarray]:
        """
        Initializes genetic population in Structure of Arrays (SoA) layout using
        compiled Numba JIT routines with mixed initial depths and polar hyperplanes.
        """
        shape = (self.population_size, self.max_nodes)
        if rng is not None:
            seed_numba_rng(int(rng.integers(1, 2**31 - 1)))

        f_pool = np.asarray(feature_indices, dtype=np.int32)
        matrices: Dict[str, np.ndarray] = {
            "feature_matrix": np.empty(shape, dtype=np.int16),
            "threshold_matrix": np.empty(shape, dtype=np.float32),
            "left_child_matrix": np.empty(shape, dtype=np.int16),
            "right_child_matrix": np.empty(shape, dtype=np.int16),
            "leaf_weight_matrix": np.empty(shape, dtype=np.float32),
            "nan_direction_matrix": np.empty(shape, dtype=np.int8),
            "smoothing_matrix": np.empty(shape, dtype=np.float32),
        }

        if self.oblique:
            matrices["feature_matrix_2"] = np.empty(shape, dtype=np.int16)
            matrices["weight_matrix_1"] = np.empty(shape, dtype=np.float32)
            matrices["weight_matrix_2"] = np.empty(shape, dtype=np.float32)
            f2_arr = matrices["feature_matrix_2"]
            w1_arr = matrices["weight_matrix_1"]
            w2_arr = matrices["weight_matrix_2"]
        else:
            f2_arr = np.empty((1, 1), dtype=np.int16)
            w1_arr = np.empty((1, 1), dtype=np.float32)
            w2_arr = np.empty((1, 1), dtype=np.float32)

        smooth_min, smooth_max = float(self.smoothing_bounds[0]), float(self.smoothing_bounds[1])
        jit_init_population(
            matrices["feature_matrix"],
            matrices["threshold_matrix"],
            matrices["left_child_matrix"],
            matrices["right_child_matrix"],
            matrices["leaf_weight_matrix"],
            matrices["nan_direction_matrix"],
            matrices["smoothing_matrix"],
            f2_arr,
            w1_arr,
            w2_arr,
            bool(self.oblique),
            f_pool,
            smooth_min,
            smooth_max,
        )
        return matrices

    def _apply_goss(self, gradients: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Gradient-Based One-Side Sampling (GOSS) with empty-tail safety."""
        n_samples = len(gradients)
        if gradients.ndim == 1:
            abs_grads = np.abs(gradients)
        else:
            abs_grads = np.max(np.abs(gradients), axis=1)

        sorted_idx = np.argsort(abs_grads)[::-1]
        n_top = min(n_samples, max(2, int(self.top_rate * n_samples)))
        n_other = max(2, int(self.other_rate * n_samples))

        top_indices = sorted_idx[:n_top]
        rest_indices = sorted_idx[n_top:]

        sample_size = min(len(rest_indices), n_other)
        if sample_size > 0:
            sampled_indices = rng.choice(rest_indices, size=sample_size, replace=False)
            selected_indices = np.concatenate([top_indices, sampled_indices])
            weights = np.ones(len(selected_indices), dtype=np.float32)
            weight_scale = float(len(rest_indices)) / float(sample_size)
            weights[len(top_indices):] = np.float32(weight_scale)
        else:
            selected_indices = top_indices
            weights = np.ones(len(selected_indices), dtype=np.float32)

        return selected_indices, weights

    def _pack_ensemble_arrays(self) -> None:
        """Packs trained trees and multipliers into contiguous SoA arrays for fast inference."""
        n_trees = len(self.trees_)
        cache_key = (
            tuple(id(t) for t in self.trees_),
            tuple(float(w) for w in self.tree_weights_),
            float(self.learning_rate),
        )
        if n_trees == 0:
            self._packed_cache_key_ = cache_key
            self._packed_arrays_ = None
            return

        max_n = self.max_nodes
        has_obl = bool(self.oblique and "feature_matrix_2" in self.trees_[0])

        f1_mat = np.empty((n_trees, max_n), dtype=np.int16)
        thresh_mat = np.empty((n_trees, max_n), dtype=np.float32)
        lc_mat = np.empty((n_trees, max_n), dtype=np.int16)
        rc_mat = np.empty((n_trees, max_n), dtype=np.int16)
        lw_mat = np.empty((n_trees, max_n), dtype=np.float32)
        nan_mat = np.empty((n_trees, max_n), dtype=np.int8)
        smooth_mat = np.empty((n_trees, max_n), dtype=np.float32)

        if has_obl:
            f2_mat = np.empty((n_trees, max_n), dtype=np.int16)
            w1_mat = np.empty((n_trees, max_n), dtype=np.float32)
            w2_mat = np.empty((n_trees, max_n), dtype=np.float32)
        else:
            f2_mat = np.empty((1, 1), dtype=np.int16)
            w1_mat = np.empty((1, 1), dtype=np.float32)
            w2_mat = np.empty((1, 1), dtype=np.float32)

        tree_mults = np.empty(n_trees, dtype=np.float32)
        tree_classes = np.empty(n_trees, dtype=np.int32)

        for idx, tree in enumerate(self.trees_):
            f1_mat[idx] = tree["feature_matrix"]
            thresh_mat[idx] = tree["threshold_matrix"]
            lc_mat[idx] = tree["left_child_matrix"]
            rc_mat[idx] = tree["right_child_matrix"]
            lw_mat[idx] = tree["leaf_weight_matrix"]
            nan_mat[idx] = tree["nan_direction_matrix"]
            smooth_mat[idx] = tree["smoothing_matrix"]
            if has_obl:
                f2_mat[idx] = tree["feature_matrix_2"]
                w1_mat[idx] = tree["weight_matrix_1"]
                w2_mat[idx] = tree["weight_matrix_2"]
            tw = self.tree_weights_[idx] if idx < len(self.tree_weights_) else 1.0
            tree_mults[idx] = np.float32(self.learning_rate * tw)
            tree_classes[idx] = np.int32(tree.get("class_idx", 0))

        self._packed_arrays_ = (
            f1_mat, thresh_mat, lc_mat, rc_mat, lw_mat, nan_mat, smooth_mat,
            f2_mat, w1_mat, w2_mat, tree_mults, tree_classes, has_obl
        )
        self._packed_cache_key_ = cache_key

    def _fit_ensemble(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[Tuple[Any, Any]] = None,
        early_stopping_rounds: Optional[int] = None,
    ):
        """Executes bilevel gradient boosting and fused Numba JIT evolutionary tree search."""
        booster_mode = str(self.booster).lower()
        if booster_mode not in ("gbtree", "dart"):
            raise ValueError(f"Unsupported booster='{self.booster}'. Expected 'gbtree' or 'dart'.")

        if early_stopping_rounds is not None:
            if eval_set is None:
                raise ValueError("`early_stopping_rounds` requires `eval_set=(X_val, y_val)` to be provided.")
            if (
                isinstance(early_stopping_rounds, bool)
                or not isinstance(early_stopping_rounds, (int, np.integer))
                or int(early_stopping_rounds) < 1
            ):
                raise ValueError(
                    f"`early_stopping_rounds` must be a positive integer, got {early_stopping_rounds!r}."
                )

        is_clf = isinstance(self, ClassifierMixin)

        # 0. Strict scikit-learn input & target validation (sets n_features_in_ / feature_names_in_)
        X_in = self._validate_X_input(X, reset=True)
        n_samples_raw = len(X_in)
        y_arr = self._validate_y_input(y, n_samples_raw, is_classifier=is_clf)

        sw: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw = _check_sample_weight(
                sample_weight, X_in, dtype=np.float64, ensure_non_negative=True
            )
            if float(np.sum(sw)) <= 0.0:
                raise ValueError("Total sample_weight must be strictly positive.")

        if self.random_state is not None:
            seed_int = int(self.random_state) & 0x7FFFFFFF
            rng = np.random.default_rng(self.random_state)
        else:
            rng = np.random.default_rng()
            seed_int = int(rng.integers(1, 2**31 - 1))

        # Seed Numba's isolated internal RNG without mutating host NumPy global state
        seed_numba_rng(seed_int)

        # 1. Initialize Loss and Target
        loss_fn, y_processed, base_pred = self._init_loss_and_target(y_arr, sample_weight=sw)
        self.loss_fn_ = loss_fn
        self.base_pred_ = base_pred
        self.is_multiclass_ = getattr(self, "is_multiclass_", False)
        self.n_classes_ = getattr(self, "n_classes_", 2)

        # 2. CatBoost-style Native Categorical Support & Z-score Numerical Standardization
        self.encoder_ = EvoTargetEncoder(categorical_features=self.cat_features, scale_numeric=True)
        enc_n_classes = self.n_classes_ if self.is_multiclass_ else None
        enc_target = y_processed.astype(np.int64) if self.is_multiclass_ else y_processed
        X_enc, target_sums, counts = self.encoder_.fit_transform(
            X_in, enc_target, random_state=seed_int, n_classes=enc_n_classes, sample_weight=sw
        )
        self.prior_ = np.float32(self.encoder_.prior)
        self.cat_indices_arr_ = np.array(self.encoder_.categorical_indices_, dtype=np.int32)
        self.is_cat_mask_ = self.encoder_.is_cat_mask_
        has_categoricals = len(self.cat_indices_arr_) > 0

        n_samples, n_features = X_enc.shape
        n_channels = self.n_classes_ if self.is_multiclass_ else 1

        # 3. Validation Set Setup
        has_eval = eval_set is not None
        if has_eval:
            X_val_raw, y_val_raw = eval_set
            X_val_in = self._validate_X_input(X_val_raw, reset=False)
            y_val_arr = self._validate_y_input(y_val_raw, len(X_val_in), is_classifier=is_clf)
            if is_clf:
                class_set = set(self.classes_.tolist())
                unseen = [val for val in np.unique(y_val_arr).tolist() if val not in class_set]
                if unseen:
                    raise ValueError(
                        f"Validation set contains unseen class labels: {unseen}. "
                        f"Expected subset of {self.classes_.tolist()}."
                    )
                if self.is_multiclass_:
                    class_to_idx = {c: i for i, c in enumerate(self.classes_)}
                    y_val_processed = np.array([class_to_idx[val] for val in y_val_arr], dtype=np.int64)
                else:
                    y_val_processed = np.where(y_val_arr == self.classes_[1], 1.0, 0.0).astype(np.float32)
            else:
                y_val_processed = np.asarray(y_val_arr, dtype=np.float32)
            X_val_enc, val_tsums, val_counts = self.encoder_.transform(X_val_in)
            val_tree_preds_ = [] if booster_mode == "dart" else None

        self.trees_ = []
        self.tree_weights_ = []
        self.train_loss_history_ = []
        self.val_loss_history_ = []

        past_train_preds = [] if booster_mode == "dart" else None
        best_val_loss = np.inf
        no_improvement_count = 0
        best_iteration = 0
        best_tree_weights: List[float] = []

        # Incremental cumulative margins for O(M) gbtree updates
        if self.is_multiclass_:
            f_accum = np.zeros((n_samples, self.n_classes_), dtype=np.float32) + self.base_pred_
            if has_eval:
                f_val_accum = np.zeros((X_val_enc.shape[0], self.n_classes_), dtype=np.float32) + self.base_pred_
        else:
            f_accum = np.full(n_samples, self.base_pred_, dtype=np.float32)
            if has_eval:
                f_val_accum = np.full(X_val_enc.shape[0], self.base_pred_, dtype=np.float32)

        if self.verbose:
            task_str = f"Multi-Class ({self.n_classes_} classes)" if self.is_multiclass_ else "Binary/Regression"
            mode_str = "Oblique (Bivariate Linear)" if self.oblique else "Axis-Aligned"
            booster_str = f"{booster_mode.upper()}" + (" (GOSS)" if self.goss else "")
            print(f"[EvoGBM] Training Initiated | Task: {task_str} | Booster: {booster_str} | Mode: {mode_str} | Estimators: {self.n_estimators}")

        # --- SEQUENTIAL GRADIENT BOOSTING LOOP ---
        for round_idx in range(self.n_estimators):
            # A. DART (Tree Dropout)
            dropped_indices: List[int] = []
            if booster_mode == "dart" and len(self.trees_) > 0:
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
            if booster_mode != "dart":
                f_current = f_accum
            else:
                if self.is_multiclass_:
                    f_current = np.zeros((n_samples, self.n_classes_), dtype=np.float32) + self.base_pred_
                    dropped_set = set(dropped_indices)
                    for t_i in range(len(self.trees_)):
                        if t_i not in dropped_set:
                            ch = self.trees_[t_i]["class_idx"]
                            f_current[:, ch] += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]
                else:
                    f_current = np.full(n_samples, self.base_pred_, dtype=np.float32)
                    dropped_set = set(dropped_indices)
                    for t_i in range(len(self.trees_)):
                        if t_i not in dropped_set:
                            f_current += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]

            # C. Compute 1st and 2nd Order Loss Derivatives in a Single Pass
            all_gradients, all_hessians = self.loss_fn_.grad_hess(y_processed, f_current)

            new_tree_weight = (1.0 / (k_dropped + 1.0)) if (booster_mode == "dart" and k_dropped > 0) else 1.0

            # Iterate through channels (classes) for current round
            for ch in range(n_channels):
                if self.is_multiclass_:
                    gradients = all_gradients[:, ch]
                    hessians = all_hessians[:, ch]
                else:
                    gradients = all_gradients
                    hessians = all_hessians

                tsum_ch = target_sums[ch] if (has_categoricals and target_sums.ndim == 3) else target_sums

                # D. Subsampling (GOSS, Permutation-Prefix Subsampling, or Uniform Stochastic)
                step_weights = None
                if self.goss and n_samples > 20:
                    goss_input = gradients * sw if sw is not None else gradients
                    row_indices, goss_weights = self._apply_goss(goss_input, rng)
                    step_weights = (
                        (sw[row_indices] * goss_weights).astype(np.float64)
                        if sw is not None
                        else goss_weights
                    )
                    X_sub = X_enc[row_indices]
                    tsum_sub = tsum_ch[row_indices] if has_categoricals else tsum_ch
                    cnt_sub = counts[row_indices] if has_categoricals else counts
                    grad_sub = gradients[row_indices]
                    hess_sub = hessians[row_indices]
                elif self.prefix_subsampling and n_samples > 10:
                    perm = rng.permutation(n_samples)
                    cutoff = int(rng.integers(max(10, n_samples // 2), n_samples + 1))
                    row_indices = perm[:cutoff]
                    step_weights = sw[row_indices] if sw is not None else None
                    X_sub = X_enc[row_indices]
                    tsum_sub = tsum_ch[row_indices] if has_categoricals else tsum_ch
                    cnt_sub = counts[row_indices] if has_categoricals else counts
                    grad_sub = gradients[row_indices]
                    hess_sub = hessians[row_indices]
                elif self.subsample < 1.0:
                    sub_size = max(10, int(n_samples * self.subsample))
                    row_indices = rng.choice(n_samples, size=sub_size, replace=False)
                    step_weights = sw[row_indices] if sw is not None else None
                    X_sub = X_enc[row_indices]
                    tsum_sub = tsum_ch[row_indices] if has_categoricals else tsum_ch
                    cnt_sub = counts[row_indices] if has_categoricals else counts
                    grad_sub = gradients[row_indices]
                    hess_sub = hessians[row_indices]
                else:
                    # Zero-copy fast path when using all samples
                    step_weights = sw
                    X_sub = X_enc
                    tsum_sub = tsum_ch
                    cnt_sub = counts
                    grad_sub = gradients
                    hess_sub = hessians

                if self.colsample_bytree < 1.0:
                    col_size = max(1, int(n_features * self.colsample_bytree))
                    col_indices = rng.choice(n_features, size=col_size, replace=False).astype(np.int32)
                else:
                    col_indices = np.arange(n_features, dtype=np.int32)

                # E. Initialize Genetic Population (using global seeded Numba RNG cleanly)
                smooth_min, smooth_max = float(self.smoothing_bounds[0]), float(self.smoothing_bounds[1])
                matrices = self._init_population(col_indices, rng=None)
                crossover = SoAMatrixCrossover()
                mutations = [
                    ThresholdGaussianMutation(
                        mutation_rate=self.mutation_rate, noise_scale=float(self.threshold_mutation_scale)
                    ),
                    ObliqueToggleMutation(mutation_rate=self.mutation_rate, n_features=n_features, feature_indices=col_indices),
                    NaNBitFlipMutation(mutation_rate=self.mutation_rate),
                    NodeSplitMutation(
                        mutation_rate=self.mutation_rate, max_nodes=self.max_nodes,
                        n_features=n_features, feature_indices=col_indices,
                        prune_prob=float(self.prune_prob), smooth_min=smooth_min, smooth_max=smooth_max,
                    ),
                ]
                if self.oblique:
                    mutations.append(
                        WeightGaussianMutation(
                            mutation_rate=self.mutation_rate, noise_scale=float(self.angle_mutation_scale)
                        )
                    )
                if has_categoricals:
                    mutations.append(
                        SmoothingGaussianMutation(
                            mutation_rate=self.mutation_rate, noise_scale=float(self.smoothing_mutation_scale),
                            smooth_min=smooth_min, smooth_max=smooth_max,
                        )
                    )

                evolver = PopulationEvolver(
                    matrices=matrices,
                    evaluator=None,
                    mutations=mutations,
                    crossover=crossover,
                    elitism_ratio=self.elitism_ratio,
                    tournament_size=int(self.tournament_size),
                    feature_indices=col_indices,
                    has_categoricals=has_categoricals,
                    mutation_rate=self.mutation_rate,
                    prune_prob=float(self.prune_prob),
                    smooth_min=smooth_min,
                    smooth_max=smooth_max,
                    rng=rng,
                )

                best_fitness = -np.inf
                best_tree_snapshot = None

                # F. Fused Evolutionary Generations Loop
                for gen in range(self.generations):
                    progress = gen / max(1, self.generations - 1)
                    curr_mut = self.mutation_rate * (1.0 - 0.7 * progress)
                    for op in mutations:
                        if hasattr(op, "mutation_rate"):
                            op.mutation_rate = curr_mut

                    fitness_scores = evolver.evaluate_population_gradients(
                        X_sub, tsum_sub, cnt_sub, self.prior_, self.is_cat_mask_,
                        grad_sub, hess_sub, self.gamma, self.lambda_reg,
                        sample_weights=step_weights,
                        has_categoricals=has_categoricals,
                    )

                    gen_best = int(np.argmax(fitness_scores))
                    if best_tree_snapshot is None or fitness_scores[gen_best] > best_fitness:
                        best_fitness = float(fitness_scores[gen_best])
                        best_tree_snapshot = {k: matrices[k][gen_best].copy() for k in matrices}

                    if gen < self.generations - 1:
                        evolver.evolve_generation(fitness_scores)

                winning_tree = best_tree_snapshot
                winning_tree["class_idx"] = ch
                self.trees_.append(winning_tree)
                self.tree_weights_.append(new_tree_weight)

                f2_val = winning_tree["feature_matrix_2"].reshape(1, -1) if self.oblique else None
                w1_val = winning_tree["weight_matrix_1"].reshape(1, -1) if self.oblique else None
                w2_val = winning_tree["weight_matrix_2"].reshape(1, -1) if self.oblique else None

                tree_pred = predict_tree_cpu(
                    X_enc, 0,
                    winning_tree["feature_matrix"].reshape(1, -1),
                    winning_tree["threshold_matrix"].reshape(1, -1),
                    winning_tree["left_child_matrix"].reshape(1, -1),
                    winning_tree["right_child_matrix"].reshape(1, -1),
                    winning_tree["leaf_weight_matrix"].reshape(1, -1),
                    winning_tree["nan_direction_matrix"].reshape(1, -1),
                    tsum_ch, counts,
                    winning_tree["smoothing_matrix"].reshape(1, -1),
                    self.prior_, self.cat_indices_arr_,
                    feature_matrix_2=f2_val,
                    weight_matrix_1=w1_val,
                    weight_matrix_2=w2_val,
                )

                if booster_mode == "dart":
                    past_train_preds.append(tree_pred)
                elif self.is_multiclass_:
                    f_accum[:, ch] += np.float32(self.learning_rate) * tree_pred
                else:
                    f_accum += np.float32(self.learning_rate) * tree_pred

                if has_eval:
                    val_tsum_ch = val_tsums[ch] if (has_categoricals and val_tsums.ndim == 3) else val_tsums
                    val_pred = predict_tree_cpu(
                        X_val_enc, 0,
                        winning_tree["feature_matrix"].reshape(1, -1),
                        winning_tree["threshold_matrix"].reshape(1, -1),
                        winning_tree["left_child_matrix"].reshape(1, -1),
                        winning_tree["right_child_matrix"].reshape(1, -1),
                        winning_tree["leaf_weight_matrix"].reshape(1, -1),
                        winning_tree["nan_direction_matrix"].reshape(1, -1),
                        val_tsum_ch, val_counts,
                        winning_tree["smoothing_matrix"].reshape(1, -1),
                        self.prior_, self.cat_indices_arr_,
                        feature_matrix_2=f2_val,
                        weight_matrix_1=w1_val,
                        weight_matrix_2=w2_val,
                    )
                    if booster_mode == "dart":
                        val_tree_preds_.append(val_pred)
                    elif self.is_multiclass_:
                        f_val_accum[:, ch] += np.float32(self.learning_rate) * val_pred
                    else:
                        f_val_accum += np.float32(self.learning_rate) * val_pred

            # G. DART Rescaling applied ONCE per round after all K channels are fitted
            if booster_mode == "dart" and k_dropped > 0:
                scale_factor = float(k_dropped) / (k_dropped + 1.0)
                for d_idx in dropped_indices:
                    self.tree_weights_[d_idx] *= scale_factor

            # Evaluate full ensemble training loss after full round
            if booster_mode != "dart":
                f_full = f_accum
            else:
                if self.is_multiclass_:
                    f_full = np.zeros((n_samples, self.n_classes_), dtype=np.float32) + self.base_pred_
                    for t_i in range(len(self.trees_)):
                        ch = self.trees_[t_i]["class_idx"]
                        f_full[:, ch] += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]
                else:
                    f_full = np.full(n_samples, self.base_pred_, dtype=np.float32)
                    for t_i in range(len(self.trees_)):
                        f_full += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]

            train_loss = self.loss_fn_.loss(y_processed, f_full, sample_weight=sw)
            self.train_loss_history_.append(train_loss)

            # Evaluate validation loss and early stopping snapshot
            val_str = ""
            if has_eval:
                if booster_mode != "dart":
                    f_val = f_val_accum
                else:
                    n_val = X_val_enc.shape[0]
                    if self.is_multiclass_:
                        f_val = np.zeros((n_val, self.n_classes_), dtype=np.float32) + self.base_pred_
                        for t_i in range(len(self.trees_)):
                            ch = self.trees_[t_i]["class_idx"]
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
                    best_tree_weights = list(self.tree_weights_)
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1

                self.best_iteration_ = best_iteration

            if self.verbose and ((round_idx + 1) % max(1, self.n_estimators // 5) == 0 or round_idx == 0):
                dart_str = f" [Dropped: {k_dropped}]" if booster_mode == "dart" and k_dropped > 0 else ""
                print(f"  [Round {round_idx+1:02d}/{self.n_estimators:02d}]{dart_str} TrainLoss: {train_loss:.4f}{val_str} | Fitness: {best_fitness:.4f}")

            if has_eval and early_stopping_rounds is not None and no_improvement_count >= early_stopping_rounds:
                keep_trees = max(n_channels, best_iteration * n_channels)
                self.trees_ = self.trees_[:keep_trees]
                self.tree_weights_ = list(best_tree_weights[:keep_trees]) if best_tree_weights else self.tree_weights_[:keep_trees]
                self.best_iteration_ = best_iteration
                if self.verbose:
                    print(f"  [Early Stopping] Triggered at round {round_idx+1}. Restored best round {best_iteration} (ValLoss: {best_val_loss:.4f}).")
                break

        self.is_fitted_ = True
        self._pack_ensemble_arrays()
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """Oblique Structural Gain feature importance (normalized to sum to 1.0).

        Each reachable internal node distributes its cumulative subtree leaf
        weight magnitude proportionally across its squared directional
        projection weights (`w1**2` and `w2**2`). Computed directly from the
        fitted ensemble with zero post-hoc permutation overhead.

        Returns
        -------
        importances : ndarray of shape (n_features_in_,)
            Non-negative feature importance shares summing to `1.0` (or all
            zeros if the ensemble contains no active splits).
        """
        check_is_fitted(self, "is_fitted_")
        importances = np.zeros(self.n_features_in_, dtype=np.float64)

        for t_idx, tree in enumerate(self.trees_):
            tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
            f1_mat = tree["feature_matrix"]
            l_mat = tree["left_child_matrix"]
            r_mat = tree["right_child_matrix"]
            leaf_w = tree["leaf_weight_matrix"]
            max_n = len(f1_mat)
            has_oblique = "feature_matrix_2" in tree

            if has_oblique:
                f2_mat = tree["feature_matrix_2"]
                w1_mat = tree["weight_matrix_1"]
                w2_mat = tree["weight_matrix_2"]

            def _subtree_leaf_impact(u: int, depth_guard: int = 0) -> float:
                if u < 0 or u >= max_n or depth_guard > max_n:
                    return 0.0
                if f1_mat[u] == -1:
                    return float(np.abs(leaf_w[u]))
                lc = int(l_mat[u]) if l_mat[u] > 0 else (2 * u + 1)
                rc = int(r_mat[u]) if r_mat[u] > 0 else (2 * u + 2)
                return _subtree_leaf_impact(lc, depth_guard + 1) + _subtree_leaf_impact(rc, depth_guard + 1)

            visited = set()
            queue = [0]
            while queue:
                node_idx = queue.pop(0)
                if node_idx < 0 or node_idx >= max_n or node_idx in visited:
                    continue
                visited.add(node_idx)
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
                    impact = _subtree_leaf_impact(node_idx) * tw
                    if impact <= 0.0:
                        continue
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
        """Compute raw ensemble margins via a single packed Numba dispatch.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Input feature matrix.

        Returns
        -------
        raw_predictions : ndarray
            Shape `(n_samples,)` for regression and binary classification,
            or `(n_samples, n_classes)` for multi-class Softmax models.
        """
        check_is_fitted(self, "is_fitted_")
        X_in = self._validate_X_input(X, reset=False)
        X_enc, target_sums, counts = self.encoder_.transform(X_in)
        n_samples = X_enc.shape[0]
        is_mc = bool(getattr(self, "is_multiclass_", False))
        n_cls = int(getattr(self, "n_classes_", 2))

        cache_key = (
            tuple(id(t) for t in self.trees_),
            tuple(float(w) for w in self.tree_weights_),
            float(self.learning_rate),
        )
        if getattr(self, "_packed_cache_key_", None) != cache_key:
            self._pack_ensemble_arrays()

        if self._packed_arrays_ is None:
            if is_mc:
                return np.zeros((n_samples, n_cls), dtype=np.float32) + self.base_pred_
            return np.full(n_samples, self.base_pred_, dtype=np.float32)

        (
            f1_mat, thresh_mat, lc_mat, rc_mat, lw_mat, nan_mat, smooth_mat,
            f2_mat, w1_mat, w2_mat, tree_mults, tree_classes, has_obl
        ) = self._packed_arrays_

        if is_mc:
            base_arr = np.asarray(self.base_pred_, dtype=np.float32).reshape(-1)
        else:
            base_arr = np.array([float(self.base_pred_)], dtype=np.float32)

        is_cat_mask = getattr(self, "is_cat_mask_", self.encoder_.is_cat_mask_)
        has_cat = len(self.cat_indices_arr_) > 0

        out = predict_ensemble_cpu(
            X_enc, f1_mat, thresh_mat, lc_mat, rc_mat, lw_mat, nan_mat, smooth_mat,
            f2_mat, w1_mat, w2_mat, tree_mults, tree_classes,
            base_arr, np.float32(self.learning_rate), is_mc, n_cls,
            target_sums, counts, self.prior_, is_cat_mask, has_cat, has_obl,
        )
        return out if is_mc else out[:, 0]

    def to_c_code(self, filepath: str, function_name: str = "evogbm_predict") -> str:
        """Export a trained numerical ensemble to standalone ANSI C99 code.

        Generates a self-contained `.c` file with zero Python or runtime
        library dependencies (only standard `math.h`).

        Parameters
        ----------
        filepath : str
            Destination path where the generated C99 source file is written.
        function_name : str, default="evogbm_predict"
            Name of the exported C inference function.

        Returns
        -------
        c_source : str
            Complete generated ANSI C99 source code.

        Raises
        ------
        NotImplementedError
            If the estimator was fitted with categorical features.
        """
        check_is_fitted(self, "is_fitted_")
        if len(self.cat_indices_arr_) > 0:
            raise NotImplementedError(
                "to_c_code() supports numerical features only; encode categorical attributes "
                "prior to fitting before exporting to standalone ANSI C99."
            )

        is_mc = getattr(self, "is_multiclass_", False)
        n_classes = getattr(self, "n_classes_", 2)
        n_feats = self.n_features_in_
        is_classifier = isinstance(self, ClassifierMixin)

        def _generate_node_c(tree, node_idx, indent="    "):
            max_n = len(tree["feature_matrix"])
            if node_idx < 0 or node_idx >= max_n:
                return f"{indent}return 0.0f;\n"

            f1 = int(tree["feature_matrix"][node_idx])
            left_c = int(tree["left_child_matrix"][node_idx])
            right_c = int(tree["right_child_matrix"][node_idx])
            if f1 == -1 or left_c < 0 or right_c < 0 or left_c >= max_n or right_c >= max_n:
                leaf_w = float(tree["leaf_weight_matrix"][node_idx])
                return f"{indent}return {leaf_w:.8f}f;\n"

            thresh = float(tree["threshold_matrix"][node_idx])
            nan_dir = int(tree["nan_direction_matrix"][node_idx])
            has_oblique = "feature_matrix_2" in tree and int(tree["feature_matrix_2"][node_idx]) >= 0

            if has_oblique:
                f2 = int(tree["feature_matrix_2"][node_idx])
                w1 = float(tree["weight_matrix_1"][node_idx])
                w2 = float(tree["weight_matrix_2"][node_idx])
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

        c_lines = [
            "/* Auto-generated by EvoGBM Standalone C-Code Exporter */",
            "#include <math.h>",
            "#include <stdlib.h>",
            "#include <stdio.h>\n",
            f"#define EVOGBM_N_FEATURES {n_feats}",
        ]
        if is_mc:
            c_lines.append(f"#define EVOGBM_N_CLASSES {n_classes}")
        c_lines.append(f"#define EVOGBM_N_TREES {len(self.trees_)}\n")

        c_lines.append("static const float EVOGBM_MEANS[EVOGBM_N_FEATURES] = {")
        means_str = ", ".join(f"{self.encoder_.numeric_means_.get(i, 0.0):.8f}f" for i in range(n_feats))
        c_lines.append(f"    {means_str}\n}};")

        c_lines.append("static const float EVOGBM_STDS[EVOGBM_N_FEATURES] = {")
        stds_str = ", ".join(f"{self.encoder_.numeric_stds_.get(i, 1.0):.8f}f" for i in range(n_feats))
        c_lines.append(f"    {stds_str}\n}};\n")

        for t_idx, tree in enumerate(self.trees_):
            c_lines.append(f"static inline float eval_tree_{t_idx}(const float* x) {{")
            c_lines.append(_generate_node_c(tree, 0, "    "))
            c_lines.append("}\n")

        if is_mc:
            base_vals = ", ".join(f"{float(v):.8f}f" for v in np.asarray(self.base_pred_, dtype=np.float32).reshape(-1))
            c_lines.append(f"void {function_name}(const float* x_raw, float* out_probabilities) {{")
            c_lines.append("    float x[EVOGBM_N_FEATURES];")
            c_lines.append("    for (int i = 0; i < EVOGBM_N_FEATURES; i++) {")
            c_lines.append("        x[i] = (x_raw[i] - EVOGBM_MEANS[i]) / EVOGBM_STDS[i];")
            c_lines.append("    }")
            c_lines.append(f"    float logits[EVOGBM_N_CLASSES] = {{{base_vals}}};")
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                ch = tree.get("class_idx", 0)
                c_lines.append(f"    logits[{ch}] += {self.learning_rate:.8f}f * {tw:.8f}f * eval_tree_{t_idx}(x);")
            c_lines.append("    float max_logit = logits[0];")
            c_lines.append("    for (int c = 1; c < EVOGBM_N_CLASSES; c++) {")
            c_lines.append("        if (logits[c] > max_logit) max_logit = logits[c];")
            c_lines.append("    }")
            c_lines.append("    float sum_exp = 0.0f;")
            c_lines.append("    for (int c = 0; c < EVOGBM_N_CLASSES; c++) {")
            c_lines.append("        out_probabilities[c] = expf(logits[c] - max_logit);")
            c_lines.append("        sum_exp += out_probabilities[c];")
            c_lines.append("    }")
            c_lines.append("    for (int c = 0; c < EVOGBM_N_CLASSES; c++) {")
            c_lines.append("        out_probabilities[c] /= sum_exp;")
            c_lines.append("    }")
            c_lines.append("}\n")

        elif is_classifier:
            c_lines.append(f"void {function_name}(const float* x_raw, float* out_probabilities) {{")
            c_lines.append("    float x[EVOGBM_N_FEATURES];")
            c_lines.append("    for (int i = 0; i < EVOGBM_N_FEATURES; i++) {")
            c_lines.append("        x[i] = (x_raw[i] - EVOGBM_MEANS[i]) / EVOGBM_STDS[i];")
            c_lines.append("    }")
            c_lines.append(f"    float margin = {float(self.base_pred_):.8f}f;")
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                c_lines.append(f"    margin += {self.learning_rate:.8f}f * {tw:.8f}f * eval_tree_{t_idx}(x);")
            c_lines.append("    if (margin < -30.0f) margin = -30.0f;")
            c_lines.append("    if (margin > 30.0f) margin = 30.0f;")
            c_lines.append("    float p = 1.0f / (1.0f + expf(-margin));")
            c_lines.append("    out_probabilities[0] = 1.0f - p;")
            c_lines.append("    out_probabilities[1] = p;")
            c_lines.append("}\n")

        else:
            c_lines.append(f"float {function_name}(const float* x_raw) {{")
            c_lines.append("    float x[EVOGBM_N_FEATURES];")
            c_lines.append("    for (int i = 0; i < EVOGBM_N_FEATURES; i++) {")
            c_lines.append("        x[i] = (x_raw[i] - EVOGBM_MEANS[i]) / EVOGBM_STDS[i];")
            c_lines.append("    }")
            c_lines.append(f"    float pred = {float(self.base_pred_):.8f}f;")
            for t_idx, tree in enumerate(self.trees_):
                tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
                c_lines.append(f"    pred += {self.learning_rate:.8f}f * {tw:.8f}f * eval_tree_{t_idx}(x);")
            c_lines.append("    return pred;")
            c_lines.append("}\n")

        full_c_code = "\n".join(c_lines)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_c_code)

        return full_c_code


# =====================================================================
# 2. EVOGBM CLASSIFIER (BINARY & MULTI-CLASS CLASSIFICATION)
# =====================================================================
class EvoGBMClassifier(ClassifierMixin, BaseEvoGBM):
    """Evolutionary Oblique Gradient Boosting classifier.

    Supports binary classification (`BinaryCrossEntropyLoss`), multi-class
    classification (`SoftmaxCrossEntropyLoss` with class-specific one-vs-rest
    ordered target encoding for categorical features), and custom objectives
    for binary classification.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Unique class labels observed during `fit`.
    n_classes_ : int
        Number of target classes.
    n_features_in_ : int
        Number of features seen during `fit`.
    is_multiclass_ : bool
        `True` when fitted on three or more classes without a custom objective.
    best_iteration_ : int or None
        Best boosting iteration selected when `early_stopping_rounds` is set.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Normalized Oblique Structural Gain importance shares.

    Examples
    --------
    ```python
    from sklearn.datasets import load_breast_cancer
    from evogbm import EvoGBMClassifier

    X, y = load_breast_cancer(return_X_y=True)
    clf = EvoGBMClassifier(n_estimators=30, learning_rate=0.10, random_state=42)
    clf.fit(X, y)
    probs = clf.predict_proba(X)
    ```
    """

    def _init_loss_and_target(
        self, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> Tuple[BaseLoss, np.ndarray, Any]:
        self.classes_ = unique_labels(y)
        n_classes = len(self.classes_)

        if n_classes < 2:
            raise ValueError(
                f"The target 'y' needs to have at least 2 classes, got {n_classes} class: {self.classes_}."
            )

        if self.objective is not None:
            if n_classes != 2:
                raise ValueError(
                    f"Custom `objective` in EvoGBMClassifier supports binary classification "
                    f"(2 classes) only; got {n_classes} classes."
                )
            self.is_multiclass_ = False
            self.n_classes_ = 2
            loss_fn = CustomObjectiveLoss(self.objective)
            y_binary = np.where(y == self.classes_[1], 1.0, 0.0).astype(np.float32)
            base_pred = 0.0
            return loss_fn, y_binary, base_pred

        if n_classes == 2:
            self.is_multiclass_ = False
            self.n_classes_ = 2
            y_binary = np.where(y == self.classes_[1], 1.0, 0.0).astype(np.float32)
            raw_mean = (
                np.average(y_binary, weights=sample_weight)
                if sample_weight is not None
                else np.mean(y_binary)
            )
            p_mean = np.clip(raw_mean, 1e-4, 1.0 - 1e-4)
            base_pred = float(np.log(p_mean / (1.0 - p_mean)))
            loss_fn = BinaryCrossEntropyLoss()
            return loss_fn, y_binary, base_pred

        self.is_multiclass_ = True
        self.n_classes_ = n_classes
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_indices = np.array([class_to_idx[val] for val in y], dtype=np.int64)
        base_pred = np.zeros(self.n_classes_, dtype=np.float32)
        loss_fn = SoftmaxCrossEntropyLoss(self.n_classes_)
        return loss_fn, y_indices, base_pred

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[Tuple[Any, Any]] = None,
        early_stopping_rounds: Optional[int] = None,
    ):
        """Fit the classification ensemble on training data.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Training features (numeric, categorical, and `NaN` values supported).
        y : array-like of shape (n_samples,)
            Target class labels.
        sample_weight : array-like of shape (n_samples,) or None, default=None
            Optional non-negative sample weights applied to initial log-odds,
            numeric standardization, Taylor gradients/Hessians, and training loss.
        eval_set : tuple of (X_val, y_val) or None, default=None
            Optional validation pair monitored for early stopping.
        early_stopping_rounds : int or None, default=None
            Stop training and restore the best snapshot if validation loss
            does not improve for this many consecutive rounds. Requires `eval_set`.

        Returns
        -------
        self : EvoGBMClassifier
            Fitted estimator.
        """
        return self._fit_ensemble(
            X,
            y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
        )

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict class probabilities for input samples.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        probabilities : ndarray of shape (n_samples, n_classes)
            Estimated class probabilities summing to 1 along each row.
        """
        raw_pred = self.predict_raw(X)
        if self.is_multiclass_:
            return self.loss_fn_.transform_raw(raw_pred)
        p1 = self.loss_fn_.transform_raw(raw_pred)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict class labels for input samples.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels from `classes_`.
        """
        probs = self.predict_proba(X)
        class_indices = np.argmax(probs, axis=1)
        return self.classes_[class_indices]


# =====================================================================
# 3. EVOGBM REGRESSOR (CONTINUOUS REGRESSION)
# =====================================================================
class EvoGBMRegressor(RegressorMixin, BaseEvoGBM):
    """Evolutionary Oblique Gradient Boosting regressor.

    Optimizes squared-error loss (`SquaredErrorLoss`) by default or a
    user-supplied differentiable objective callable.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during `fit`.
    best_iteration_ : int or None
        Best boosting iteration selected when `early_stopping_rounds` is set.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Normalized Oblique Structural Gain importance shares.

    Examples
    --------
    ```python
    from sklearn.datasets import load_diabetes
    from evogbm import EvoGBMRegressor

    X, y = load_diabetes(return_X_y=True)
    reg = EvoGBMRegressor(n_estimators=30, learning_rate=0.15, random_state=42)
    reg.fit(X, y)
    preds = reg.predict(X)
    ```
    """

    def _init_loss_and_target(
        self, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> Tuple[BaseLoss, np.ndarray, Any]:
        y_continuous = np.asarray(y, dtype=np.float32)
        if self.objective is not None:
            loss_fn = CustomObjectiveLoss(self.objective)
            base_pred = 0.0
        else:
            loss_fn = SquaredErrorLoss()
            base_pred = (
                float(np.average(y_continuous, weights=sample_weight))
                if sample_weight is not None
                else float(np.mean(y_continuous))
            )
        return loss_fn, y_continuous, base_pred

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[Tuple[Any, Any]] = None,
        early_stopping_rounds: Optional[int] = None,
    ):
        """Fit the continuous regression ensemble on training data.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Training features (numeric, categorical, and `NaN` values supported).
        y : array-like of shape (n_samples,)
            Continuous target values.
        sample_weight : array-like of shape (n_samples,) or None, default=None
            Optional non-negative sample weights applied to initial mean,
            numeric standardization, Taylor gradients/Hessians, and training loss.
        eval_set : tuple of (X_val, y_val) or None, default=None
            Optional validation pair monitored for early stopping.
        early_stopping_rounds : int or None, default=None
            Stop training and restore the best snapshot if validation loss
            does not improve for this many consecutive rounds. Requires `eval_set`.

        Returns
        -------
        self : EvoGBMRegressor
            Fitted estimator.
        """
        return self._fit_ensemble(
            X,
            y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
        )

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict continuous target values for input samples.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted numeric values.
        """
        return self.predict_raw(X)
