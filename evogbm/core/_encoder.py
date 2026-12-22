"""
EvoGBM Native Categorical Support and Ordered Target Encoder Module
=====================================================================

Preprocesses raw tabular inputs (continuous numerical, nominal categorical,
missing values, strings) into contiguous float32 feature matrices and
CatBoost-style ordered target statistics.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from numba import njit


@njit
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


@njit
def _ordered_cumsum_weighted_jit(
    mapped_col: np.ndarray, y_perm: np.ndarray, w_perm: np.ndarray, n_unique: int
):
    """Computes weighted online ordered target sums and weight totals without leakage."""
    n_samples = len(mapped_col)
    running_sums = np.zeros(n_unique, dtype=np.float64)
    running_counts = np.zeros(n_unique, dtype=np.float64)
    col_tsum = np.zeros(n_samples, dtype=np.float32)
    col_cnt = np.zeros(n_samples, dtype=np.int32)

    for i in range(n_samples):
        c_id = mapped_col[i]
        col_tsum[i] = np.float32(running_sums[c_id])
        col_cnt[i] = np.int32(round(running_counts[c_id]))
        wi = w_perm[i]
        if wi > 0.0:
            running_sums[c_id] += np.float64(y_perm[i]) * wi
            running_counts[c_id] += wi

    return (
        col_tsum,
        col_cnt,
        running_sums.astype(np.float32),
        np.rint(running_counts).astype(np.int32),
    )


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

    def _detect_categorical_columns(
        self, X: Union[pd.DataFrame, np.ndarray]
    ) -> Tuple[np.ndarray, List[str], List[int]]:
        """Inspects input data types, extracts feature names, and identifies categorical column indices."""
        if isinstance(X, pd.DataFrame):
            feature_names = [str(c) for c in X.columns]
            n_features = X.shape[1]
            cat_indices = []
            X_values = X.values

            if np.iscomplexobj(X_values):
                raise ValueError("Complex data not supported")

            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, str) and col in feature_names:
                        cat_indices.append(feature_names.index(col))
                    elif isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            else:
                for idx in range(n_features):
                    dtype = X.iloc[:, idx].dtype
                    if pd.api.types.is_complex_dtype(dtype):
                        raise ValueError("Complex data not supported")
                    is_cat = (
                        pd.api.types.is_string_dtype(dtype)
                        or pd.api.types.is_object_dtype(dtype)
                        or isinstance(dtype, pd.CategoricalDtype)
                        or str(dtype).lower() in ("object", "category", "string", "str")
                    )
                    if pd.api.types.is_object_dtype(dtype):
                        col_slice = X_values[:, idx]
                        for v in col_slice:
                            if pd.isna(v):
                                continue
                            self._validate_object_element(v)
                    if is_cat:
                        cat_indices.append(idx)
        else:
            X_values = np.asarray(X)
            if np.iscomplexobj(X_values):
                raise ValueError("Complex data not supported")
            n_features = X_values.shape[1]
            feature_names = [f"f_{i}" for i in range(n_features)]
            cat_indices = []

            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            elif not np.issubdtype(X_values.dtype, np.number) and not np.issubdtype(X_values.dtype, np.bool_):
                # Scan object/string columns: reject unhashable/unsupported objects,
                # skip leading NaNs/None to identify string categorical columns.
                n_rows = X_values.shape[0]
                for idx in range(n_features):
                    col_slice = X_values[:, idx]
                    found_non_numeric = False
                    for r_i in range(n_rows):
                        v = col_slice[r_i]
                        if pd.isna(v):
                            continue
                        is_str = self._validate_object_element(v)
                        if is_str:
                            found_non_numeric = True
                    if found_non_numeric:
                        cat_indices.append(idx)

        return X_values, feature_names, sorted(list(set(cat_indices)))

    @staticmethod
    def _to_float32_column(col_vals: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(col_vals):
            raise ValueError("Complex data not supported")
        if col_vals.dtype == object:
            for v in col_vals:
                if pd.isna(v):
                    continue
                if isinstance(v, (complex, np.complexfloating)):
                    raise ValueError("Complex data not supported")
                if not isinstance(v, (int, float, bool, np.number, np.bool_)):
                    if isinstance(v, (str, bytes)):
                        try:
                            float(v)
                        except ValueError as exc:
                            raise ValueError(f"could not convert string to float: {v!r}") from exc
                    else:
                        raise TypeError(
                            f"float() argument must be a string or a real number, not '{type(v).__name__}'"
                        )
        try:
            col_f64 = col_vals.astype(np.float64)
        except TypeError:
            raise
        except ValueError:
            col_f64 = pd.to_numeric(pd.Series(col_vals), errors="raise").to_numpy(dtype=np.float64)
        if np.any(np.isinf(col_f64)):
            raise ValueError("Input X contains infinity or a value too large for dtype('float32').")
        col_f32 = col_f64.astype(np.float32)
        if np.any(np.isinf(col_f32)):
            raise ValueError("Input X contains infinity or a value too large for dtype('float32').")
        return col_f32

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
        self._fitted_on_dataframe_ = isinstance(X, pd.DataFrame)
        self._raw_columns_ = list(X.columns) if self._fitted_on_dataframe_ else []
        X_raw, self.feature_names_, self.categorical_indices_ = self._detect_categorical_columns(X)
        n_samples, n_features = X_raw.shape
        self._n_features_ = n_features
        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

        self.is_cat_mask_ = np.zeros(n_features, dtype=np.bool_)
        for c_idx in self.categorical_indices_:
            self.is_cat_mask_[c_idx] = True

        self.numeric_means_ = {}
        self.numeric_stds_ = {}
        self.category_mappings_ = {}
        self.global_category_stats_ = {}
        is_multiclass_ovr = n_classes is not None and int(n_classes) >= 3
        self.n_target_channels_ = int(n_classes) if is_multiclass_ovr else 1

        self.prior = 0.0

        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)

        # 1. Process Numeric Columns (Z-score standardization)
        num_indices = [i for i in range(n_features) if not self.is_cat_mask_[i]]
        for num_idx in num_indices:
            num_arr = self._to_float32_column(X_raw[:, num_idx])
            if self.scale_numeric:
                valid = ~np.isnan(num_arr)
                if np.any(valid):
                    valid_vals = num_arr[valid]
                    if sw is not None:
                        w_valid = sw[valid]
                        w_sum = float(np.sum(w_valid))
                        if w_sum > 0.0:
                            mean_val = float(np.average(valid_vals, weights=w_valid))
                            std_val = float(np.sqrt(np.average((valid_vals - mean_val) ** 2, weights=w_valid)))
                        else:
                            mean_val = 0.0
                            std_val = 1.0
                    else:
                        mean_val = float(np.mean(valid_vals))
                        std_val = float(np.std(valid_vals))
                else:
                    mean_val = 0.0
                    std_val = 1.0
                denom = float(std_val + 1e-8) if std_val > 1e-8 else 1.0
                self.numeric_means_[num_idx] = mean_val
                self.numeric_stds_[num_idx] = denom
                X_encoded[:, num_idx] = (num_arr - mean_val) / denom
            else:
                X_encoded[:, num_idx] = num_arr

        # Skip allocating target_sums / counts full matrices when purely numeric
        if len(self.categorical_indices_) == 0:
            self.is_fitted_ = True
            dummy_sums = np.zeros((1, 1), dtype=np.float32)
            dummy_counts = np.zeros((1, 1), dtype=np.int32)
            return X_encoded, dummy_sums, dummy_counts

        counts = np.zeros((n_samples, n_features), dtype=np.int32)

        # 2. CatBoost Ordered Target Encoding on Categorical Columns
        permutation = rng.permutation(n_samples)
        inverse_perm = np.argsort(permutation)
        X_permuted = X_raw[permutation]
        w_perm = None if sw is None else sw[permutation]

        def _weighted_mean_std(vals: np.ndarray) -> Tuple[float, float]:
            if sw is not None and float(np.sum(sw)) > 0.0:
                m = float(np.average(vals, weights=sw))
                s = float(np.sqrt(np.average((vals - m) ** 2, weights=sw)))
            else:
                m = float(np.mean(vals))
                s = float(np.std(vals))
            if s < 1e-6:
                s = 1.0
            return m, s

        if is_multiclass_ovr:
            n_ch = self.n_target_channels_
            y_int = np.asarray(y, dtype=np.int64)
            y_perm_channels = []
            for c in range(n_ch):
                y_c = (y_int == c).astype(np.float32)
                yc_mean, yc_std = _weighted_mean_std(y_c)
                y_perm_channels.append(((y_c[permutation] - yc_mean) / yc_std).astype(np.float32))

            target_sums = np.zeros((n_ch, n_samples, n_features), dtype=np.float32)

            for cat_idx in self.categorical_indices_:
                raw_col_perm = X_permuted[:, cat_idx]
                str_col = np.where(pd.isna(raw_col_perm), "__MISSING__", raw_col_perm.astype(str))
                unique_cats, mapped_col_perm = np.unique(str_col, return_inverse=True)
                self.category_mappings_[cat_idx] = {cat: int(code) for code, cat in enumerate(unique_cats)}

                n_unique = len(unique_cats)
                mapped_i32 = mapped_col_perm.astype(np.int32)
                global_sums_mat = np.zeros((n_ch, n_unique), dtype=np.float32)
                global_counts = None

                for c in range(n_ch):
                    if w_perm is not None:
                        col_tsum_perm, col_cnt_perm, running_sums, running_counts = _ordered_cumsum_weighted_jit(
                            mapped_i32, y_perm_channels[c], w_perm, n_unique
                        )
                    else:
                        col_tsum_perm, col_cnt_perm, running_sums, running_counts = _ordered_cumsum_jit(
                            mapped_i32, y_perm_channels[c], n_unique
                        )
                    smoothed_est = col_tsum_perm / (col_cnt_perm + 1.0)
                    est_std = float(np.std(smoothed_est))
                    if est_std > 1e-6:
                        col_tsum_perm /= est_std
                        running_sums /= est_std

                    target_sums[c, :, cat_idx] = col_tsum_perm[inverse_perm]
                    global_sums_mat[c] = running_sums
                    if c == 0:
                        counts[:, cat_idx] = col_cnt_perm[inverse_perm]
                        global_counts = running_counts

                X_encoded[:, cat_idx] = mapped_col_perm[inverse_perm].astype(np.float32)
                self.global_category_stats_[cat_idx] = {
                    "sums": global_sums_mat,
                    "counts": global_counts,
                }
        else:
            y_arr = np.asarray(y, dtype=np.float32)
            y_mean, y_std = _weighted_mean_std(y_arr)
            y_permuted = ((y_arr[permutation] - y_mean) / y_std).astype(np.float32)
            target_sums = np.zeros((n_samples, n_features), dtype=np.float32)

            for cat_idx in self.categorical_indices_:
                raw_col_perm = X_permuted[:, cat_idx]
                str_col = np.where(pd.isna(raw_col_perm), "__MISSING__", raw_col_perm.astype(str))
                unique_cats, mapped_col_perm = np.unique(str_col, return_inverse=True)
                self.category_mappings_[cat_idx] = {cat: int(code) for code, cat in enumerate(unique_cats)}

                n_unique = len(unique_cats)
                if w_perm is not None:
                    col_tsum_perm, col_cnt_perm, running_sums, running_counts = _ordered_cumsum_weighted_jit(
                        mapped_col_perm.astype(np.int32), y_permuted, w_perm, n_unique
                    )
                else:
                    col_tsum_perm, col_cnt_perm, running_sums, running_counts = _ordered_cumsum_jit(
                        mapped_col_perm.astype(np.int32), y_permuted, n_unique
                    )

                smoothed_est = col_tsum_perm / (col_cnt_perm + 1.0)
                est_std = float(np.std(smoothed_est))
                if est_std > 1e-6:
                    col_tsum_perm /= est_std
                    running_sums /= est_std

                X_encoded[:, cat_idx] = mapped_col_perm[inverse_perm].astype(np.float32)
                target_sums[:, cat_idx] = col_tsum_perm[inverse_perm]
                counts[:, cat_idx] = col_cnt_perm[inverse_perm]

                self.global_category_stats_[cat_idx] = {
                    "sums": running_sums,
                    "counts": running_counts,
                }

        self.is_fitted_ = True
        return X_encoded, target_sums, counts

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

        if isinstance(X, pd.DataFrame) and self._fitted_on_dataframe_:
            got_cols = list(X.columns)
            if len(got_cols) != len(self._raw_columns_) or set(got_cols) != set(self._raw_columns_):
                raise ValueError(
                    f"Feature names mismatch: expected columns {self._raw_columns_}, got {got_cols}."
                )
            X_raw = X[self._raw_columns_].values
        else:
            X_raw = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)

        if X_raw.ndim != 2:
            raise ValueError(f"Expected 2D array, got {X_raw.ndim}D array instead.")
        n_samples, n_features = X_raw.shape
        if n_features != self._n_features_:
            raise ValueError(
                f"X has {n_features} features, but EvoTargetEncoder is expecting {self._n_features_} features as input."
            )
        if np.iscomplexobj(X_raw):
            raise ValueError("Complex data not supported")
        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)

        # Numeric Columns
        num_indices = [i for i in range(n_features) if not self.is_cat_mask_[i]]
        for num_idx in num_indices:
            num_arr = self._to_float32_column(X_raw[:, num_idx])
            if self.scale_numeric and num_idx in self.numeric_means_:
                mean_val = self.numeric_means_[num_idx]
                denom = self.numeric_stds_[num_idx]
                X_encoded[:, num_idx] = (num_arr - mean_val) / denom
            else:
                X_encoded[:, num_idx] = num_arr

        if len(self.categorical_indices_) == 0:
            dummy_sums = np.zeros((1, 1), dtype=np.float32)
            dummy_counts = np.zeros((1, 1), dtype=np.int32)
            return X_encoded, dummy_sums, dummy_counts

        n_ch = getattr(self, "n_target_channels_", 1)
        if n_ch > 1:
            target_sums = np.zeros((n_ch, n_samples, n_features), dtype=np.float32)
        else:
            target_sums = np.zeros((n_samples, n_features), dtype=np.float32)
        counts = np.zeros((n_samples, n_features), dtype=np.int32)

        # Vectorized Categorical Columns Mapping
        for cat_idx in self.categorical_indices_:
            raw_col = X_raw[:, cat_idx]
            str_col = np.where(pd.isna(raw_col), "__MISSING__", raw_col.astype(str))

            mapping = self.category_mappings_[cat_idx]
            stats = self.global_category_stats_[cat_idx]
            g_sums = stats["sums"]
            g_counts = stats["counts"]

            codes = pd.Series(str_col).map(mapping).fillna(-1).to_numpy(dtype=np.int32)
            valid = codes >= 0
            safe_codes = np.where(valid, codes, 0)

            X_encoded[:, cat_idx] = codes.astype(np.float32)
            if n_ch > 1:
                for c in range(n_ch):
                    target_sums[c, :, cat_idx] = np.where(valid, g_sums[c, safe_codes], np.float32(0.0))
            else:
                target_sums[:, cat_idx] = np.where(valid, g_sums[safe_codes], np.float32(0.0))
            counts[:, cat_idx] = np.where(valid, g_counts[safe_codes], np.int32(0))

        return X_encoded, target_sums, counts

    @property
    def categorical_features(self) -> List[int]:
        """Backward compatibility property returning list of categorical column indices."""
        return self.categorical_indices_
