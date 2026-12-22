"""
EvoGBM Native Categorical Support and Ordered Target Encoder Module
=====================================================================

Preprocesses raw tabular inputs (continuous numerical, nominal categorical,
missing values, strings) into contiguous float32 feature matrices and
CatBoost-style ordered target statistics.
"""

from typing import Dict, List, Optional, Tuple, Union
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
        self.is_fitted_: bool = False

    def _detect_categorical_columns(
        self, X: Union[pd.DataFrame, np.ndarray]
    ) -> Tuple[np.ndarray, List[str], List[int]]:
        """Inspects input data types, extracts feature names, and identifies categorical column indices."""
        if isinstance(X, pd.DataFrame):
            feature_names = [str(c) for c in X.columns]
            n_features = X.shape[1]
            cat_indices = []

            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, str) and col in feature_names:
                        cat_indices.append(feature_names.index(col))
                    elif isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            else:
                for idx, col_name in enumerate(feature_names):
                    dtype = X[col_name].dtype
                    is_cat = (
                        pd.api.types.is_string_dtype(dtype)
                        or pd.api.types.is_object_dtype(dtype)
                        or isinstance(dtype, pd.CategoricalDtype)
                        or str(dtype).lower() in ("object", "category", "string", "str")
                    )
                    if is_cat:
                        cat_indices.append(idx)

            X_values = X.values
        else:
            X_values = np.asarray(X)
            n_features = X_values.shape[1]
            feature_names = [f"f_{i}" for i in range(n_features)]
            cat_indices = []

            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            elif not np.issubdtype(X_values.dtype, np.number) and not np.issubdtype(X_values.dtype, np.bool_):
                # Scan past leading NaNs/None to identify string or non-numeric object columns
                n_rows = X_values.shape[0]
                for idx in range(n_features):
                    col_slice = X_values[:, idx]
                    found_non_numeric = False
                    for r_i in range(n_rows):
                        v = col_slice[r_i]
                        if pd.isna(v):
                            continue
                        if isinstance(v, (str, bytes)) or not isinstance(v, (int, float, bool, np.number, np.bool_)):
                            found_non_numeric = True
                        break
                    if found_non_numeric:
                        cat_indices.append(idx)

        return X_values, feature_names, sorted(list(set(cat_indices)))

    @staticmethod
    def _to_float32_column(col_vals: np.ndarray) -> np.ndarray:
        try:
            return col_vals.astype(np.float32)
        except (ValueError, TypeError):
            return pd.to_numeric(pd.Series(col_vals), errors="coerce").to_numpy(dtype=np.float32)

    def fit_transform(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        random_state: Optional[int] = None,
        n_classes: Optional[int] = None,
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
        X_raw, self.feature_names_, self.categorical_indices_ = self._detect_categorical_columns(X)
        n_samples, n_features = X_raw.shape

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

        if is_multiclass_ovr:
            n_ch = self.n_target_channels_
            y_int = np.asarray(y, dtype=np.int64)
            y_perm_channels = []
            for c in range(n_ch):
                y_c = (y_int == c).astype(np.float32)
                yc_mean = float(np.mean(y_c))
                yc_std = float(np.std(y_c))
                if yc_std < 1e-6:
                    yc_std = 1.0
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
            y_mean = float(np.mean(y_arr))
            y_std = float(np.std(y_arr))
            if y_std < 1e-6:
                y_std = 1.0
            y_permuted = ((y_arr[permutation] - y_mean) / y_std).astype(np.float32)
            target_sums = np.zeros((n_samples, n_features), dtype=np.float32)

            for cat_idx in self.categorical_indices_:
                raw_col_perm = X_permuted[:, cat_idx]
                str_col = np.where(pd.isna(raw_col_perm), "__MISSING__", raw_col_perm.astype(str))
                unique_cats, mapped_col_perm = np.unique(str_col, return_inverse=True)
                self.category_mappings_[cat_idx] = {cat: int(code) for code, cat in enumerate(unique_cats)}

                n_unique = len(unique_cats)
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
        """
        if not self.is_fitted_:
            raise RuntimeError("Encoder must be fitted via fit_transform before calling transform.")

        if isinstance(X, pd.DataFrame):
            if self.feature_names_ and all(col in X.columns for col in self.feature_names_):
                X_raw = X[self.feature_names_].values
            else:
                X_raw = X.values
        else:
            X_raw = np.asarray(X)

        n_samples, n_features = X_raw.shape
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
