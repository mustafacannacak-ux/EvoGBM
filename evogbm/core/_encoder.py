"""
Input preprocessing.

Turns a raw table (numeric columns, string/categorical columns, missing
values) into a float32 matrix, and computes the ordered target statistics
used for categorical splits.
"""

from numbers import Integral
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from numba import prange

from ._jit import cached_njit

_MISSING_KEY = "__MISSING__"

# pandas.api.types.infer_dtype results that need no element-by-element check
_PLAIN_NUMERIC_KINDS = {"integer", "floating", "mixed-integer-float", "boolean", "empty"}

_INF_MESSAGE = "Input X contains infinity or a value too large for dtype('float32')."

# Above this many cells, transform() standardizes with the parallel kernel
_PARALLEL_CELLS = 200_000


@cached_njit(parallel=True, error_model="numpy")
def _standardize_jit(X, means, scales, out):
    """out = (float32(X) - means) / scales; returns the number of infinite inputs."""
    n_infinite = 0
    for i in prange(X.shape[0]):
        for j in range(X.shape[1]):
            value = np.float32(X[i, j])
            n_infinite += np.isinf(value)
            out[i, j] = (value - means[j]) / scales[j]
    return n_infinite


@cached_njit()
def _ordered_cumsum_jit(mapped_col: np.ndarray, y_perm: np.ndarray, n_unique: int):
    """Computes online ordered target sums and counts without future target leakage."""
    n_samples = len(mapped_col)
    running_sums = np.zeros(n_unique, dtype=np.float32)
    running_counts = np.zeros(n_unique, dtype=np.int32)
    col_tsum = np.zeros(n_samples, dtype=np.float32)
    col_cnt = np.zeros(n_samples, dtype=np.int32)

    for i in range(n_samples):
        c_id = mapped_col[i]
        col_tsum[i] = running_sums[c_id]
        col_cnt[i] = running_counts[c_id]
        running_sums[c_id] += y_perm[i]
        running_counts[c_id] += 1

    return col_tsum, col_cnt, running_sums, running_counts


@cached_njit()
def _ordered_cumsum_weighted_jit(
    mapped_col: np.ndarray, y_perm: np.ndarray, w_perm: np.ndarray, n_unique: int
):
    """Computes weighted online ordered target sums and weight totals without leakage."""
    n_samples = len(mapped_col)
    running_sums = np.zeros(n_unique, dtype=np.float64)
    running_counts = np.zeros(n_unique, dtype=np.float64)
    col_tsum = np.zeros(n_samples, dtype=np.float32)
    col_cnt = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        c_id = mapped_col[i]
        col_tsum[i] = np.float32(running_sums[c_id])
        col_cnt[i] = running_counts[c_id]
        wi = w_perm[i]
        if wi > 0.0:
            running_sums[c_id] += np.float64(y_perm[i]) * wi
            running_counts[c_id] += wi

    return col_tsum, col_cnt, running_sums.astype(np.float32), running_counts


def _category_key(value: Any) -> str:
    """Text key of a category. Whole floats match integers: pandas turns an
    integer column into floats as soon as one value is missing."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _category_keys(col: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Return integer codes and the key of each code; missing values get their own key."""
    codes, uniques = pd.factorize(col, use_na_sentinel=True)
    keys = [_category_key(u) for u in uniques]
    if np.any(codes < 0):
        codes = np.where(codes < 0, len(keys), codes)
        keys.append(_MISSING_KEY)
    return codes, keys


def _weighted_mean_std(
    values: np.ndarray, sample_weight: Optional[np.ndarray]
) -> Tuple[float, float]:
    """Mean and standard deviation; plain ones when the weights are absent or all zero."""
    if sample_weight is not None and float(np.sum(sample_weight)) > 0.0:
        mean = float(np.average(values, weights=sample_weight))
        std = float(np.sqrt(np.average((values - mean) ** 2, weights=sample_weight)))
    else:
        mean = float(np.mean(values))
        std = float(np.std(values))
    return mean, std


class EvoTargetEncoder:
    """Fold-local ordered target encoder with native categorical support.

    Key features:

    - Automatic categorical detection for pandas DataFrames and NumPy arrays
      (including columns with leading `NaN` values).
    - Permutation-ordered target statistics preventing target leakage.
    - Class-specific one-vs-rest 3D target statistics for multi-class Softmax
      boosting (`n_classes >= 3`).
    - Z-score standardization of continuous numerical columns.
    - Safe out-of-vocabulary (OOV) fallback and missing-value (`NaN`) handling.

    Parameters
    ----------
    categorical_features : list of (int or str) or None, default=None
        Explicit categorical column indices or DataFrame names. Auto-detected
        when `None`.
    scale_numeric : bool, default=True
        Standardize numerical columns to zero mean and unit variance using
        training-fold statistics.
    """

    def __init__(self, categorical_features: Optional[List[Union[int, str]]] = None, scale_numeric: bool = True):
        self.user_categorical_features = categorical_features
        self.scale_numeric = scale_numeric
        self.categorical_indices_: List[int] = []
        self.is_cat_mask_: np.ndarray = np.zeros(0, dtype=np.bool_)
        self.feature_names_: List[str] = []
        self.numeric_means_: Dict[int, float] = {}
        self.numeric_stds_: Dict[int, float] = {}
        self.prior: float = 0.0
        self.category_mappings_: Dict[int, Dict[str, int]] = {}
        self.global_category_stats_: Dict[int, Dict[str, np.ndarray]] = {}
        self.n_target_channels_: int = 1
        self._fitted_on_dataframe_: bool = False
        self._raw_columns_: List[Any] = []
        self._n_features_: int = 0
        self.is_fitted_: bool = False

    @staticmethod
    def _validate_object_element(v: Any) -> bool:
        """Validate a non-missing element from an object column; return True if categorical."""
        if isinstance(v, (complex, np.complexfloating)):
            raise ValueError("Complex data not supported")
        if isinstance(v, (str, bytes)):
            return True
        if isinstance(v, (int, float, bool, np.number, np.bool_)):
            return False
        raise TypeError(
            f"float() argument must be a string or a real number, not '{type(v).__name__}'"
        )

    @classmethod
    def _object_column_is_categorical(cls, col: np.ndarray) -> bool:
        """Check the elements of an object/string column; True if it contains text."""
        kind = pd.api.types.infer_dtype(col, skipna=True)
        if kind == "string":
            return True
        if kind in _PLAIN_NUMERIC_KINDS:
            return False
        # Mixed content: every element has to be validated.
        return any([cls._validate_object_element(v) for v in col if not pd.isna(v)])

    def _resolve_user_categoricals(
        self, columns: Optional[List[Any]], n_features: int
    ) -> List[int]:
        """Translate `cat_features` (names or positions) into column positions."""
        names = None if columns is None else [str(c) for c in columns]
        indices = []
        for col in self.user_categorical_features:
            if isinstance(col, str):
                if names is None:
                    raise ValueError(
                        f"cat_features contains the column name {col!r}, but X is not a DataFrame."
                    )
                if col not in names:
                    raise ValueError(f"cat_features column {col!r} not found in X.")
                indices.append(names.index(col))
            elif isinstance(col, Integral) and not isinstance(col, bool):
                if not 0 <= col < n_features:
                    raise ValueError(
                        f"cat_features index {col} is out of range for X with {n_features} features."
                    )
                indices.append(int(col))
            else:
                raise ValueError(
                    f"cat_features must contain column names or integer positions, got {col!r}."
                )
        return indices

    def _detect_categorical_columns(self, X: Union[pd.DataFrame, np.ndarray]) -> List[int]:
        """Sorted positions of the categorical columns, given by the user or detected by dtype."""
        is_frame = isinstance(X, pd.DataFrame)
        n_features = X.shape[1]
        if self.user_categorical_features is not None:
            columns = list(X.columns) if is_frame else None
            return sorted(set(self._resolve_user_categoricals(columns, n_features)))

        if is_frame:
            cat_indices = []
            for idx, dtype in enumerate(X.dtypes):
                if pd.api.types.is_object_dtype(dtype):
                    self._object_column_is_categorical(X.iloc[:, idx].to_numpy())
                    cat_indices.append(idx)
                elif isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(dtype):
                    cat_indices.append(idx)
            return cat_indices

        if X.dtype.kind in "biufc":
            return []
        return [i for i in range(n_features) if self._object_column_is_categorical(X[:, i])]

    @staticmethod
    def _as_table(X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Reject complex data; DataFrames stay as they are so each column keeps its dtype."""
        if isinstance(X, pd.DataFrame):
            has_complex = any(pd.api.types.is_complex_dtype(dt) for dt in X.dtypes)
        else:
            X = np.asarray(X)
            has_complex = np.iscomplexobj(X)
        if has_complex:
            raise ValueError("Complex data not supported")
        return X

    @staticmethod
    def _column(X: Union[pd.DataFrame, np.ndarray], idx: int) -> np.ndarray:
        return X.iloc[:, idx].to_numpy() if isinstance(X, pd.DataFrame) else X[:, idx]

    @classmethod
    def _numeric_column_to_float64(cls, col: np.ndarray) -> np.ndarray:
        """Convert one column of any dtype to float64, with clear errors for bad values."""
        if col.dtype.kind in "biuf":
            return col.astype(np.float64)
        if col.dtype.kind in "mM":
            raise TypeError(
                f"float() argument must be a string or a real number, not '{col.dtype}'; "
                "convert date columns to numbers first"
            )
        col = col.astype(object)
        missing = pd.isna(col)
        if pd.api.types.infer_dtype(col, skipna=True) not in _PLAIN_NUMERIC_KINDS:
            for v in col[~missing]:
                if cls._validate_object_element(v):
                    try:
                        float(v)
                    except ValueError as exc:
                        raise ValueError(f"could not convert string to float: {v!r}") from exc
        return np.where(missing, np.nan, col).astype(np.float64)

    @staticmethod
    def _uniform_block(
        X: Union[pd.DataFrame, np.ndarray], indices: List[int]
    ) -> Optional[np.ndarray]:
        """Numeric columns as one float matrix, or None if a dtype needs per-column care."""
        all_columns = len(indices) == X.shape[1]
        if isinstance(X, pd.DataFrame):
            block = X if all_columns else X.iloc[:, indices]
            plain = all(isinstance(dt, np.dtype) and dt.kind in "biuf" for dt in block.dtypes)
            block = block.to_numpy() if plain and indices else None
        else:
            block = (X if all_columns else X[:, indices]) if X.dtype.kind in "biuf" else None
        if block is not None and block.dtype.kind != "f":
            block = block.astype(np.float64)
        return block

    def _numeric_block(
        self, X: Union[pd.DataFrame, np.ndarray], indices: List[int]
    ) -> np.ndarray:
        """Numeric columns as a new float32 matrix."""
        block = self._uniform_block(X, indices)
        with np.errstate(over="ignore"):
            if block is None:
                out = np.empty((X.shape[0], len(indices)), dtype=np.float32)
                for j, idx in enumerate(indices):
                    out[:, j] = self._numeric_column_to_float64(self._column(X, idx))
            else:
                out = np.array(block, dtype=np.float32, order="C")
        if np.any(np.isinf(out)):
            raise ValueError(_INF_MESSAGE)
        return out

    def fit_transform(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        random_state: Optional[int] = None,
        n_classes: Optional[int] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit the encoder on training data and compute ordered statistics.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Raw training features.
        y : array-like of shape (n_samples,)
            Training targets (integer class indices for classification or
            continuous values for regression).
        random_state : int or None, default=None
            Seed controlling the random ordering permutation.
        n_classes : int or None, default=None
            When `n_classes >= 3` and categorical columns exist, builds a 3D
            one-vs-rest tensor of shape `(n_classes, n_samples, n_features)`.
        sample_weight : ndarray of shape (n_samples,) or None, default=None
            Optional non-negative sample weights used for numeric Z-score
            standardization and weighted ordered target statistics.

        Returns
        -------
        X_encoded : ndarray of shape (n_samples, n_features)
            Encoded `float32` feature matrix.
        target_sums : ndarray
            Running ordered target sums (`2D` or `3D` for multi-class OvR).
        counts : ndarray of shape (n_samples, n_features)
            Running ordered category occurrence counts.
        """
        rng = np.random.default_rng(random_state)
        X = self._as_table(X)
        self._fitted_on_dataframe_ = isinstance(X, pd.DataFrame)
        self._raw_columns_ = list(X.columns) if self._fitted_on_dataframe_ else []
        n_samples, n_features = X.shape
        self._n_features_ = n_features
        self.feature_names_ = (
            [str(c) for c in X.columns]
            if self._fitted_on_dataframe_
            else [f"f_{i}" for i in range(n_features)]
        )
        self.categorical_indices_ = self._detect_categorical_columns(X)
        self.is_cat_mask_ = np.zeros(n_features, dtype=np.bool_)
        self.is_cat_mask_[self.categorical_indices_] = True
        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

        self.numeric_means_ = {}
        self.numeric_stds_ = {}
        self.category_mappings_ = {}
        self.global_category_stats_ = {}
        is_multiclass_ovr = n_classes is not None and int(n_classes) >= 3
        self.n_target_channels_ = int(n_classes) if is_multiclass_ovr else 1
        self.prior = 0.0

        # Numeric columns: z-score
        num_indices = np.flatnonzero(~self.is_cat_mask_).tolist()
        block = self._numeric_block(X, num_indices)
        if self.scale_numeric:
            for j, num_idx in enumerate(num_indices):
                mean, scale = self._fit_scale(block[:, j], sw)
                self.numeric_means_[num_idx] = mean
                self.numeric_stds_[num_idx] = scale
            block = self._standardize(block, num_indices)

        if not self.categorical_indices_:
            # Purely numeric: no need for full target_sums / counts matrices
            self.is_fitted_ = True
            return block, np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float64)

        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)
        X_encoded[:, num_indices] = block

        # Categorical columns: ordered target statistics (CatBoost-style),
        # one target channel per class for multi-class problems
        if is_multiclass_ovr:
            y_int = np.asarray(y, dtype=np.int64)
            targets = [(y_int == c).astype(np.float32) for c in range(self.n_target_channels_)]
        else:
            targets = [np.asarray(y, dtype=np.float32)]

        permutation = rng.permutation(n_samples)
        targets_perm = []
        for target in targets:
            mean, std = _weighted_mean_std(target, sw)
            targets_perm.append(((target[permutation] - mean) / (std if std >= 1e-6 else 1.0)).astype(np.float32))
        w_perm = None if sw is None else sw[permutation]

        n_channels = self.n_target_channels_
        target_sums = np.zeros((n_channels, n_samples, n_features), dtype=np.float32)
        counts = np.zeros((n_samples, n_features), dtype=np.float64)

        for cat_idx in self.categorical_indices_:
            raw_codes, keys = _category_keys(self._column(X, cat_idx))
            categories = sorted(set(keys))
            mapping = {key: code for code, key in enumerate(categories)}
            self.category_mappings_[cat_idx] = mapping
            codes = np.array([mapping[key] for key in keys], dtype=np.int32)[raw_codes]
            codes_perm = codes[permutation]
            X_encoded[:, cat_idx] = codes

            global_sums = np.zeros((n_channels, len(categories)), dtype=np.float32)
            for c, target_perm in enumerate(targets_perm):
                if w_perm is None:
                    sums_perm, counts_perm, total_sums, total_counts = _ordered_cumsum_jit(
                        codes_perm, target_perm, len(categories)
                    )
                else:
                    sums_perm, counts_perm, total_sums, total_counts = _ordered_cumsum_weighted_jit(
                        codes_perm, target_perm, w_perm, len(categories)
                    )
                # Bring the encoded column to unit variance (at alpha = 1)
                est_std = float(np.std(sums_perm / (counts_perm + 1.0)))
                if est_std > 1e-6:
                    sums_perm /= est_std
                    total_sums /= est_std
                target_sums[c, permutation, cat_idx] = sums_perm
                global_sums[c] = total_sums
            counts[permutation, cat_idx] = counts_perm

            self.global_category_stats_[cat_idx] = {
                "sums": global_sums if is_multiclass_ovr else global_sums[0],
                "counts": total_counts.astype(np.float64),
            }

        self.is_fitted_ = True
        return X_encoded, target_sums if is_multiclass_ovr else target_sums[0], counts

    @staticmethod
    def _fit_scale(col: np.ndarray, sample_weight: Optional[np.ndarray]) -> Tuple[float, float]:
        """Mean and z-score denominator of one float32 column, ignoring NaN."""
        valid = ~np.isnan(col)
        mean, std = 0.0, 1.0
        if np.any(valid):
            if sample_weight is None:
                mean, std = _weighted_mean_std(col[valid], None)
            elif float(np.sum(sample_weight[valid])) > 0.0:
                mean, std = _weighted_mean_std(col[valid], sample_weight[valid])
        return mean, (float(std + 1e-8) if std > 1e-8 else 1.0)

    def _transform_numeric(
        self, X: Union[pd.DataFrame, np.ndarray], num_indices: List[int]
    ) -> np.ndarray:
        """Converted and standardized numeric columns of new data."""
        if self.scale_numeric and X.shape[0] * len(num_indices) >= _PARALLEL_CELLS:
            block = self._uniform_block(X, num_indices)
            if block is not None and block.dtype in (np.float32, np.float64):
                out = np.empty(block.shape, dtype=np.float32)
                if _standardize_jit(block, *self._scaling(num_indices), out) > 0:
                    raise ValueError(_INF_MESSAGE)
                return out
        block = self._numeric_block(X, num_indices)
        return self._standardize(block, num_indices) if self.scale_numeric else block

    def _scaling(self, num_indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        means = np.array([self.numeric_means_[i] for i in num_indices], dtype=np.float32)
        scales = np.array([self.numeric_stds_[i] for i in num_indices], dtype=np.float32)
        return means, scales

    def _standardize(self, block: np.ndarray, num_indices: List[int]) -> np.ndarray:
        """Z-score a float32 block in place with the fitted statistics."""
        means, scales = self._scaling(num_indices)
        block -= means
        block /= scales
        return block

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform unseen samples using fitted statistics.

        Parameters
        ----------
        X : pandas.DataFrame or ndarray of shape (n_samples, n_features)
            Validation or test features.

        Returns
        -------
        X_encoded : ndarray of shape (n_samples, n_features)
            Standardized numerical and integer-mapped categorical matrix.
        target_sums : ndarray
            Global training category target sums aligned to `X`.
        counts : ndarray of shape (n_samples, n_features)
            Global training category occurrence counts aligned to `X`.

        Raises
        ------
        RuntimeError
            If called before `fit_transform`.
        ValueError
            If DataFrame column names or feature counts do not match fit time.
        """
        if not self.is_fitted_:
            raise RuntimeError("Encoder must be fitted via fit_transform before calling transform.")

        X = self._as_table(X)
        if isinstance(X, pd.DataFrame) and self._fitted_on_dataframe_:
            got_cols = list(X.columns)
            if len(got_cols) != len(self._raw_columns_) or set(got_cols) != set(self._raw_columns_):
                raise ValueError(
                    f"Feature names mismatch: expected columns {self._raw_columns_}, got {got_cols}."
                )
            if got_cols != self._raw_columns_:
                X = X[self._raw_columns_]

        if X.ndim != 2:
            raise ValueError(f"Expected 2D array, got {X.ndim}D array instead.")
        n_samples, n_features = X.shape
        if n_features != self._n_features_:
            raise ValueError(
                f"X has {n_features} features, but EvoTargetEncoder is expecting {self._n_features_} features as input."
            )

        num_indices = np.flatnonzero(~self.is_cat_mask_).tolist()
        block = self._transform_numeric(X, num_indices)
        if not self.categorical_indices_:
            return block, np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float64)

        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)
        X_encoded[:, num_indices] = block
        n_channels = self.n_target_channels_
        target_sums = np.zeros((n_channels, n_samples, n_features), dtype=np.float32)
        counts = np.zeros((n_samples, n_features), dtype=np.float64)

        for cat_idx in self.categorical_indices_:
            mapping = self.category_mappings_[cat_idx]
            stats = self.global_category_stats_[cat_idx]
            raw_codes, keys = _category_keys(self._column(X, cat_idx))
            codes = np.array([mapping.get(key, -1) for key in keys], dtype=np.int32)[raw_codes]
            X_encoded[:, cat_idx] = codes

            # Unseen categories keep sum 0 and count 0, i.e. the prior
            seen = codes >= 0
            sums = np.atleast_2d(stats["sums"])
            target_sums[:, seen, cat_idx] = sums[:, codes[seen]]
            counts[seen, cat_idx] = stats["counts"][codes[seen]]

        return X_encoded, target_sums if n_channels > 1 else target_sums[0], counts

    @property
    def categorical_features(self) -> List[int]:
        """Backward compatibility property returning list of categorical column indices."""
        return self.categorical_indices_
