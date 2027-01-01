"""
Public estimators: ``BaseEvoGBM``, ``EvoGBMClassifier`` and ``EvoGBMRegressor``.

Each boosting round evolves a population of small trees whose splits may use
one feature or a weighted pair of features (``w1*x1 + w2*x2 >= theta``). Trees
are stored as flat per-node arrays so the Numba kernels can work on them
directly.
"""

from abc import ABC, abstractmethod
from numbers import Integral, Real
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

from ._c_export import ensemble_to_c
from .core._encoder import EvoTargetEncoder
from .core._evolver import PopulationEvolver, RoundData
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


# Base estimator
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
            Optional custom objective `objective(y_true, y_pred) -> (grad, hess)`,
            where `y_pred` is the raw margin and both results have its shape.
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
        random_state : int, numpy.random.RandomState or None, default=None
            Seed for the NumPy and Numba random generators. Fix it to get
            identical results across runs.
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
        if isinstance(X, pd.DataFrame):
            # check_array would build (and throw away) an object array for mixed
            # dtypes; the encoder validates the columns, so only check the shape here.
            validate_data(self, X, reset=reset, skip_check_array=True)
            for axis, what in enumerate(("sample", "feature")):
                if X.shape[axis] == 0:
                    raise ValueError(
                        f"Found array with 0 {what}(s) (shape={X.shape}) while a minimum of 1 is required."
                    )
            return X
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

    def _init_population(self, feature_indices: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Initializes genetic population in Structure of Arrays (SoA) layout using
        compiled Numba JIT routines with mixed initial depths and polar hyperplanes.
        Random numbers come from the Numba generator seeded in `_fit_ensemble`.
        """
        shape = (self.population_size, self.max_nodes)
        dtypes = {
            "feature_matrix": np.int32,
            "threshold_matrix": np.float32,
            "left_child_matrix": np.int16,
            "right_child_matrix": np.int16,
            "leaf_weight_matrix": np.float32,
            "nan_direction_matrix": np.int8,
            "smoothing_matrix": np.float32,
            "feature_matrix_2": np.int32,
            "weight_matrix_1": np.float32,
            "weight_matrix_2": np.float32,
        }
        matrices = {key: np.empty(shape, dtype=dt) for key, dt in dtypes.items()}
        smooth_min, smooth_max = self.smoothing_bounds
        jit_init_population(
            *matrices.values(),
            bool(self.oblique),
            np.asarray(feature_indices, dtype=np.int32),
            float(smooth_min),
            float(smooth_max),
        )
        if not self.oblique:
            for key in ("feature_matrix_2", "weight_matrix_1", "weight_matrix_2"):
                del matrices[key]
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

    def _tree_multipliers(self) -> np.ndarray:
        """Learning rate at fit time times the DART weight, for every tree."""
        learning_rate = getattr(self, "learning_rate_", self.learning_rate)
        return np.array([learning_rate * w for w in self.tree_weights_], dtype=np.float32)

    def _pack_ensemble_arrays(self) -> None:
        """Packs trained trees and multipliers into contiguous SoA arrays for fast inference.

        Everything is read from the fitted trees, so changing a constructor
        parameter after `fit` does not alter the predictions.
        """
        self._packed_cache_key_ = self._ensemble_cache_key()
        if not self.trees_:
            self._packed_arrays_ = None
            return

        def stack(key):
            return np.stack([tree[key] for tree in self.trees_])

        has_obl = "feature_matrix_2" in self.trees_[0]
        self._packed_arrays_ = (
            stack("feature_matrix"),
            stack("threshold_matrix"),
            stack("left_child_matrix"),
            stack("right_child_matrix"),
            stack("leaf_weight_matrix"),
            stack("nan_direction_matrix"),
            stack("smoothing_matrix"),
            stack("feature_matrix_2") if has_obl else np.empty((1, 1), dtype=np.int32),
            stack("weight_matrix_1") if has_obl else np.empty((1, 1), dtype=np.float32),
            stack("weight_matrix_2") if has_obl else np.empty((1, 1), dtype=np.float32),
            self._tree_multipliers(),
            np.array([tree["class_idx"] for tree in self.trees_], dtype=np.int32),
            has_obl,
        )

    def _ensemble_cache_key(self) -> Tuple:
        return tuple(id(t) for t in self.trees_), tuple(float(w) for w in self.tree_weights_)

    def _check_hyperparameters(self) -> None:
        """Raise `ValueError` for parameter values the training loop cannot handle."""

        def check(name, kind, low, high=None, low_open=False):
            value = getattr(self, name)
            ok = isinstance(value, kind) and not isinstance(value, (bool, np.bool_))
            ok = ok and (value > low if low_open else value >= low)
            ok = ok and (value <= high if high is not None else value < np.inf)
            if not ok:
                bounds = f"{'(' if low_open else '['}{low}, {'inf)' if high is None else f'{high}]'}"
                noun = "an integer" if kind is Integral else "a number"
                raise ValueError(f"`{name}` must be {noun} in {bounds}, got {value!r}.")

        check("n_estimators", Integral, 1)
        check("population_size", Integral, 1)
        check("generations", Integral, 1)
        check("max_nodes", Integral, 3, 32767)
        check("tournament_size", Integral, 1)
        check("learning_rate", Real, 0, low_open=True)
        for name in ("rate_drop", "skip_drop", "elitism_ratio", "mutation_rate", "prune_prob"):
            check(name, Real, 0, 1)
        for name in ("top_rate", "other_rate"):
            check(name, Real, 0, 1)
        for name in ("subsample", "colsample_bytree"):
            check(name, Real, 0, 1, low_open=True)
        for name in (
            "gamma", "lambda_reg", "angle_mutation_scale",
            "threshold_mutation_scale", "smoothing_mutation_scale",
        ):
            check(name, Real, 0)

        try:
            smooth_min, smooth_max = self.smoothing_bounds
            valid = 0 < smooth_min <= smooth_max < np.inf
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(
                f"`smoothing_bounds` must be a pair (low, high) with 0 < low <= high, got {self.smoothing_bounds!r}."
            )
        if str(self.booster).lower() not in ("gbtree", "dart"):
            raise ValueError(f"Unsupported booster='{self.booster}'. Expected 'gbtree' or 'dart'.")

    def _resolve_seed(self) -> Tuple[np.random.Generator, int]:
        """NumPy generator and the integer seed for Numba and the encoder."""
        if self.random_state is None:
            rng = np.random.default_rng()
            return rng, int(rng.integers(1, 2**31 - 1))
        seed = self.random_state
        if isinstance(seed, np.random.RandomState):
            seed = seed.randint(0, 2**31 - 1)
        return np.random.default_rng(seed), int(seed) & 0x7FFFFFFF

    def _prepare_eval_set(self, eval_set: Tuple[Any, Any], is_classifier: bool) -> Tuple:
        """Encode the validation pair; returns (y, X_encoded, target_sums, counts)."""
        X_val, y_val = eval_set
        X_val = self._validate_X_input(X_val, reset=False)
        y_val = self._validate_y_input(y_val, len(X_val), is_classifier=is_classifier)
        if is_classifier:
            class_to_idx = {c: i for i, c in enumerate(self.classes_.tolist())}
            unseen = [val for val in np.unique(y_val).tolist() if val not in class_to_idx]
            if unseen:
                raise ValueError(
                    f"Validation set contains unseen class labels: {unseen}. "
                    f"Expected subset of {self.classes_.tolist()}."
                )
            y_val = np.array(
                [class_to_idx[val] for val in y_val.tolist()],
                dtype=np.int64 if self.is_multiclass_ else np.float32,
            )
        else:
            y_val = np.asarray(y_val, dtype=np.float32)
        return (y_val, *self.encoder_.transform(X_val))

    def _sample_rows(
        self, gradients: np.ndarray, sample_weight: Optional[np.ndarray], rng: np.random.Generator
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Rows and weights for one tree: GOSS, permutation prefix or uniform.

        Returns `(None, sample_weight)` when every row is used.
        """
        n_samples = len(gradients)
        if self.goss and n_samples > 20:
            importance = gradients if sample_weight is None else gradients * sample_weight
            rows, weights = self._apply_goss(importance, rng)
            return rows, weights if sample_weight is None else sample_weight[rows] * weights

        if self.prefix_subsampling and n_samples > 10:
            permutation = rng.permutation(n_samples)
            rows = permutation[:int(rng.integers(max(10, n_samples // 2), n_samples + 1))]
        elif self.subsample < 1.0:
            size = min(n_samples, max(10, int(n_samples * self.subsample)))
            rows = rng.choice(n_samples, size=size, replace=False)
        else:
            return None, sample_weight
        return rows, None if sample_weight is None else sample_weight[rows]

    def _evolve_tree(
        self, data: RoundData, has_categoricals: bool, rng: np.random.Generator
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """Run the genetic search for one tree; returns the best tree and its fitness."""
        n_features = data.X_cols.shape[0]
        if self.colsample_bytree < 1.0:
            size = max(1, int(n_features * self.colsample_bytree))
            features = rng.choice(n_features, size=size, replace=False).astype(np.int32)
        else:
            features = np.arange(n_features, dtype=np.int32)

        rate = self.mutation_rate
        smooth_min, smooth_max = self.smoothing_bounds
        mutations = [
            ThresholdGaussianMutation(rate, noise_scale=self.threshold_mutation_scale),
            ObliqueToggleMutation(rate, n_features=n_features, feature_indices=features),
            NaNBitFlipMutation(rate),
            NodeSplitMutation(
                rate, max_nodes=self.max_nodes, n_features=n_features, feature_indices=features,
                prune_prob=self.prune_prob, smooth_min=smooth_min, smooth_max=smooth_max,
            ),
        ]
        if self.oblique:
            mutations.append(WeightGaussianMutation(rate, noise_scale=self.angle_mutation_scale))
        if has_categoricals:
            mutations.append(
                SmoothingGaussianMutation(
                    rate, noise_scale=self.smoothing_mutation_scale,
                    smooth_min=smooth_min, smooth_max=smooth_max,
                )
            )
        evolver = PopulationEvolver(
            matrices=self._init_population(features),
            mutations=mutations,
            crossover=SoAMatrixCrossover(),
            feature_indices=features,
            elitism_ratio=self.elitism_ratio,
            tournament_size=self.tournament_size,
            has_categoricals=has_categoricals,
            mutation_rate=rate,
            prune_prob=self.prune_prob,
            smooth_min=smooth_min,
            smooth_max=smooth_max,
            rng=rng,
        )
        return evolver.run(data, self.generations, self.prior_, self.gamma, self.lambda_reg)

    def _predict_one_tree(
        self, tree: Dict[str, np.ndarray], X_enc: np.ndarray, target_sums: np.ndarray, counts: np.ndarray
    ) -> np.ndarray:
        """Unscaled output of a single tree on encoded data."""
        f2, w1, w2 = (
            tree[key][None] if key in tree else None
            for key in ("feature_matrix_2", "weight_matrix_1", "weight_matrix_2")
        )
        if target_sums.ndim == 3:
            target_sums = target_sums[tree["class_idx"]]
        return predict_tree_cpu(
            X_enc, 0,
            tree["feature_matrix"][None], tree["threshold_matrix"][None],
            tree["left_child_matrix"][None], tree["right_child_matrix"][None],
            tree["leaf_weight_matrix"][None], tree["nan_direction_matrix"][None],
            target_sums, counts, tree["smoothing_matrix"][None],
            self.prior_, self.cat_indices_arr_,
            feature_matrix_2=f2, weight_matrix_1=w1, weight_matrix_2=w2,
        )

    def _base_margin(self, n_samples: int) -> np.ndarray:
        """Margins before the first tree: (n,) or (n, n_classes)."""
        shape = (n_samples, self.n_classes_) if self.is_multiclass_ else n_samples
        return np.full(shape, self.base_pred_, dtype=np.float32)

    def _add_tree(self, margin: np.ndarray, tree: Dict[str, np.ndarray], tree_pred: np.ndarray, scale) -> None:
        """margin += scale * tree_pred, on the tree's class column if multi-class."""
        target = margin[:, tree["class_idx"]] if self.is_multiclass_ else margin
        target += scale * tree_pred

    def _dart_margin(self, tree_preds: List[np.ndarray], n_samples: int, skip=frozenset()) -> np.ndarray:
        """Margins of the current DART ensemble without the trees listed in `skip`."""
        margin = self._base_margin(n_samples)
        for i, (tree, weight) in enumerate(zip(self.trees_, self.tree_weights_)):
            if i not in skip:
                self._add_tree(margin, tree, tree_preds[i], self.learning_rate_ * weight)
        return margin

    def _draw_dropped_trees(self, n_channels: int, rng: np.random.Generator) -> List[int]:
        """Indices of the trees DART leaves out this round (whole rounds at a time)."""
        n_rounds = len(self.trees_) // n_channels
        if n_rounds == 0 or rng.random() < self.skip_drop:
            return []
        rounds = [r for r in range(n_rounds) if rng.random() < self.rate_drop]
        if not rounds:
            rounds = [int(rng.integers(0, n_rounds))]
        return [r * n_channels + ch for r in rounds for ch in range(n_channels)]

    def _fit_ensemble(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[Tuple[Any, Any]] = None,
        early_stopping_rounds: Optional[int] = None,
    ):
        """Executes bilevel gradient boosting and fused Numba JIT evolutionary tree search."""
        self._check_hyperparameters()
        is_dart = str(self.booster).lower() == "dart"

        if early_stopping_rounds is not None:
            if eval_set is None:
                raise ValueError("`early_stopping_rounds` requires `eval_set=(X_val, y_val)` to be provided.")
            if (
                isinstance(early_stopping_rounds, bool)
                or not isinstance(early_stopping_rounds, Integral)
                or early_stopping_rounds < 1
            ):
                raise ValueError(
                    f"`early_stopping_rounds` must be a positive integer, got {early_stopping_rounds!r}."
                )

        is_clf = isinstance(self, ClassifierMixin)

        # Validate X/y the sklearn way; this also sets n_features_in_ and feature_names_in_.
        X_in = self._validate_X_input(X, reset=True)
        y_arr = self._validate_y_input(y, len(X_in), is_classifier=is_clf)

        sw: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw = _check_sample_weight(
                sample_weight, X_in, dtype=np.float64, ensure_non_negative=True
            )
            if float(np.sum(sw)) <= 0.0:
                raise ValueError("Total sample_weight must be strictly positive.")

        # Seed Numba's own RNG; the global NumPy RNG is left alone.
        rng, seed_int = self._resolve_seed()
        seed_numba_rng(seed_int)

        # Loss and encoded target
        self.is_multiclass_ = False
        self.n_classes_ = 2
        self.loss_fn_, y_processed, self.base_pred_ = self._init_loss_and_target(y_arr, sample_weight=sw)
        self.learning_rate_ = float(self.learning_rate)

        # Encode categoricals (ordered target stats) and standardise numeric columns
        self.encoder_ = EvoTargetEncoder(categorical_features=self.cat_features, scale_numeric=True)
        X_enc, target_sums, counts = self.encoder_.fit_transform(
            X_in, y_processed, random_state=seed_int,
            n_classes=self.n_classes_ if self.is_multiclass_ else None, sample_weight=sw,
        )
        self.prior_ = np.float32(self.encoder_.prior)
        self.cat_indices_arr_ = np.array(self.encoder_.categorical_indices_, dtype=np.int32)
        self.is_cat_mask_ = self.encoder_.is_cat_mask_
        has_categoricals = len(self.cat_indices_arr_) > 0

        n_samples, n_features = X_enc.shape
        n_channels = self.n_classes_ if self.is_multiclass_ else 1

        # The search kernel reads one feature at a time, so it gets a transposed
        # copy and only the categorical columns of the target statistics.
        X_cols = np.ascontiguousarray(X_enc.T)
        cat_slot = np.full(n_features, -1, dtype=np.int32)
        cat_slot[self.cat_indices_arr_] = np.arange(len(self.cat_indices_arr_))
        if has_categoricals:
            sums_3d = target_sums if target_sums.ndim == 3 else target_sums[None]
            sums_cols = np.ascontiguousarray(sums_3d[:, :, self.cat_indices_arr_].transpose(0, 2, 1))
            counts_cols = np.ascontiguousarray(counts[:, self.cat_indices_arr_].T)
        else:
            sums_cols = np.empty((n_channels, 0, n_samples), dtype=np.float32)
            counts_cols = np.empty((0, n_samples), dtype=np.float64)

        has_eval = eval_set is not None
        if has_eval:
            y_val, X_val_enc, val_sums, val_counts = self._prepare_eval_set(eval_set, is_clf)
            n_val = len(y_val)
            f_val = self._base_margin(n_val)

        self.trees_ = []
        self.tree_weights_ = []
        self.train_loss_history_ = []
        self.val_loss_history_ = []
        self.best_iteration_ = 0 if has_eval else None
        best_val_loss = np.inf
        best_tree_weights: List[float] = []

        # Running margins, so each gbtree round costs O(1) trees instead of O(M).
        # DART changes old tree weights and rebuilds them from the stored tree outputs.
        margin = self._base_margin(n_samples)
        step = np.float32(self.learning_rate_)
        train_preds: List[np.ndarray] = []
        val_preds: List[np.ndarray] = []

        if self.verbose:
            task_str = f"Multi-Class ({self.n_classes_} classes)" if self.is_multiclass_ else "Binary/Regression"
            mode_str = "Oblique (Bivariate Linear)" if self.oblique else "Axis-Aligned"
            booster_str = ("DART" if is_dart else "GBTREE") + (" (GOSS)" if self.goss else "")
            print(f"[EvoGBM] Training Initiated | Task: {task_str} | Booster: {booster_str} | Mode: {mode_str} | Estimators: {self.n_estimators}")

        # Boosting loop
        for round_idx in range(self.n_estimators):
            dropped = self._draw_dropped_trees(n_channels, rng) if is_dart else []
            k_dropped = len(dropped) // n_channels
            current = self._dart_margin(train_preds, n_samples, skip=set(dropped)) if dropped else margin

            all_gradients, all_hessians = self.loss_fn_.grad_hess(y_processed, current)

            # One tree per class channel
            for ch in range(n_channels):
                if self.is_multiclass_:
                    gradients = np.ascontiguousarray(all_gradients[:, ch])
                    hessians = np.ascontiguousarray(all_hessians[:, ch])
                else:
                    gradients = np.ascontiguousarray(all_gradients)
                    hessians = np.ascontiguousarray(all_hessians)

                data = RoundData(
                    X_cols, cat_slot, sums_cols[ch], counts_cols, gradients, hessians,
                    np.empty(0) if sw is None else sw,
                )
                rows, row_weights = self._sample_rows(gradients, sw, rng)
                if rows is not None:
                    data = data.take(rows, row_weights)

                tree, best_fitness = self._evolve_tree(data, has_categoricals, rng)
                tree["class_idx"] = ch
                self.trees_.append(tree)
                self.tree_weights_.append(1.0 / (k_dropped + 1.0))

                tree_pred = self._predict_one_tree(tree, X_enc, target_sums, counts)
                if is_dart:
                    train_preds.append(tree_pred)
                else:
                    self._add_tree(margin, tree, tree_pred, step)
                if has_eval:
                    val_pred = self._predict_one_tree(tree, X_val_enc, val_sums, val_counts)
                    if is_dart:
                        val_preds.append(val_pred)
                    else:
                        self._add_tree(f_val, tree, val_pred, step)

            if is_dart:
                # Rescale once per round, after all class channels are fitted
                for i in dropped:
                    self.tree_weights_[i] *= k_dropped / (k_dropped + 1.0)
                margin = self._dart_margin(train_preds, n_samples)
                if has_eval:
                    f_val = self._dart_margin(val_preds, n_val)

            train_loss = self.loss_fn_.loss(y_processed, margin, sample_weight=sw)
            self.train_loss_history_.append(train_loss)

            # Validation loss; keep a snapshot of the best round
            val_str = ""
            if has_eval:
                val_loss = self.loss_fn_.loss(y_val, f_val)
                self.val_loss_history_.append(val_loss)
                val_str = f" | ValLoss: {val_loss:.4f}"
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    self.best_iteration_ = round_idx + 1
                    best_tree_weights = list(self.tree_weights_)

            if self.verbose and ((round_idx + 1) % max(1, self.n_estimators // 5) == 0 or round_idx == 0):
                dart_str = f" [Dropped: {k_dropped}]" if k_dropped > 0 else ""
                print(f"  [Round {round_idx+1:02d}/{self.n_estimators:02d}]{dart_str} TrainLoss: {train_loss:.4f}{val_str} | Fitness: {best_fitness:.4f}")

            if (
                early_stopping_rounds is not None
                and round_idx + 1 - self.best_iteration_ >= early_stopping_rounds
            ):
                if self.verbose:
                    print(f"  [Early Stopping] Triggered at round {round_idx+1}.")
                break

        # Keep the best round whether or not the patience ran out before n_estimators
        if early_stopping_rounds is not None and best_tree_weights:
            self.trees_ = self.trees_[:len(best_tree_weights)]
            self.tree_weights_ = best_tree_weights
            if self.verbose:
                print(f"  [Early Stopping] Restored best round {self.best_iteration_} (ValLoss: {best_val_loss:.4f}).")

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
        if getattr(self, "_packed_cache_key_", None) != self._ensemble_cache_key():
            self._pack_ensemble_arrays()
        if self._packed_arrays_ is None:
            return self._base_margin(X_enc.shape[0])

        *packed, tree_mults, tree_classes, has_obl = self._packed_arrays_
        out = predict_ensemble_cpu(
            X_enc, *packed, tree_mults, tree_classes,
            np.asarray(self.base_pred_, dtype=np.float32).reshape(-1), np.float32(1.0),
            self.is_multiclass_, self.n_classes_,
            target_sums, counts, self.prior_, self.is_cat_mask_, len(self.cat_indices_arr_) > 0, has_obl,
        )
        return out if self.is_multiclass_ else out[:, 0]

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
        ValueError
            If `function_name` is not a valid C identifier.
        """
        check_is_fitted(self, "is_fitted_")
        if len(self.cat_indices_arr_) > 0:
            raise NotImplementedError(
                "to_c_code() supports numerical features only; encode categorical attributes "
                "prior to fitting before exporting to standalone ANSI C99."
            )

        c_source = ensemble_to_c(self, function_name)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(c_source)
        return c_source


# Classifier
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
        Round with the lowest validation loss, or None without `eval_set`.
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
            loss_fn = CustomObjectiveLoss(self.objective, base_loss=BinaryCrossEntropyLoss())
            y_binary = np.where(y == self.classes_[1], 1.0, 0.0).astype(np.float32)
            base_pred = 0.0
            return loss_fn, y_binary, base_pred

        if n_classes == 2:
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
            Stop training if the validation loss does not improve for this many
            consecutive rounds. The best round is restored in any case, also
            when `n_estimators` is reached first. Requires `eval_set`.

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


# Regressor
class EvoGBMRegressor(RegressorMixin, BaseEvoGBM):
    """Evolutionary Oblique Gradient Boosting regressor.

    Optimizes squared-error loss (`SquaredErrorLoss`) by default or a
    user-supplied differentiable objective callable.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during `fit`.
    best_iteration_ : int or None
        Round with the lowest validation loss, or None without `eval_set`.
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
            Stop training if the validation loss does not improve for this many
            consecutive rounds. The best round is restored in any case, also
            when `n_estimators` is reached first. Requires `eval_set`.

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
