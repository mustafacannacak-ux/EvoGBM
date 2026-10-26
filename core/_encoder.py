"""
EvoBoost Native Categorical Support and Ordered Target Encoder Module
=====================================================================

SOLID Principles Conformance:
-----------------------------
1. Single Responsibility Principle (SRP):
   Exclusively responsible for preprocessing raw tabular inputs (numerical,
   categorical, missing values, strings) into contiguous numerical matrices
   and CatBoost-style unbiased target statistics.

2. Open/Closed Principle (OCP):
   New encoding schemes (e.g., Frequency, Weight of Evidence) can be added
   by extending this class without modifying existing inference logic.

3. Dependency Inversion Principle (DIP):
   Estimators depend on this module's standard interface (`fit_transform`, `transform`)
   rather than low-level datatype manipulations.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Union, Optional, Dict


class EvoTargetEncoder:
    """
    High-performance CatBoost-style Ordered Target Encoding and Native Categorical Support engine.

    Key Features:
    -------------
    1. Automatic Type Detection: Seamlessly detects string, object, and categorical dtypes
       in pandas DataFrames or NumPy arrays.
    2. Prevention of Target Leakage (Permutation-based Ordered Statistics):
       Computes cumulative statistics under random permutations so that target values
       from future samples never leak into earlier historical rows.
    3. Missing Value (NaN) Resilience: Preserves missing values for decision tree branch routing.
    4. Out-of-Vocabulary (OOV) Resilience: Unseen categories during inference are safely assigned
       the global prior mean without raising runtime exceptions.
    """

    def __init__(self, categorical_features: Optional[List[Union[int, str]]] = None, scale_numeric: bool = True):
        """
        Parameters:
        -----------
        categorical_features : List[Union[int, str]], optional
            List of column names or indices to treat as categorical.
            If None, columns are automatically detected (CatBoost native behavior).
        scale_numeric : bool, default=True
            Automatically standardizes continuous numeric columns to zero mean and unit variance.
            Critical for oblique trees (w1*x1 + w2*x2 >= theta) to prevent large-variance
            features from dominating the hyperplanes and align with N(0, 1) thresholds.
        """
        self.user_categorical_features = categorical_features
        self.scale_numeric = scale_numeric
        self.categorical_indices_: List[int] = []
        self.feature_names_: List[str] = []
        self.numeric_means_: Dict[int, float] = {}
        self.numeric_stds_: Dict[int, float] = {}
        self.prior: float = 0.0
        self.category_mappings_: Dict[int, Dict[str, int]] = {}
        self.global_category_stats_: Dict[int, Dict[str, np.ndarray]] = {}
        self.is_fitted_: bool = False


    def _detect_categorical_columns(self, X: Union[pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, List[str], List[int]]:
        """
        Inspects input data types, extracts feature names, and identifies categorical column indices.
        """
        if isinstance(X, pd.DataFrame):
            feature_names = [str(c) for c in X.columns]
            n_features = X.shape[1]
            cat_indices = []

            # 1. User-specified columns
            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, str) and col in feature_names:
                        cat_indices.append(feature_names.index(col))
                    elif isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            else:
                # 2. Automatic Detection (CatBoost Native Mode):
                # Detect string, object, category, or text dtypes across pandas versions
                for idx, col_name in enumerate(feature_names):
                    dtype = X[col_name].dtype
                    is_cat = (
                        pd.api.types.is_string_dtype(dtype)
                        or pd.api.types.is_object_dtype(dtype)
                        or pd.api.types.is_categorical_dtype(dtype)
                        or str(dtype).lower() in ['object', 'category', 'string', 'str']
                    )
                    if is_cat:
                        cat_indices.append(idx)

            X_values = X.values
        else:
            # NumPy Array input
            X_values = np.asarray(X)
            n_features = X_values.shape[1]
            feature_names = [f"f_{i}" for i in range(n_features)]
            cat_indices = []

            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            else:
                # Inspect first row for non-numeric/string content
                for idx in range(n_features):
                    sample_val = X_values[0, idx]
                    if isinstance(sample_val, str) or not np.issubdtype(type(sample_val), np.number):
                        cat_indices.append(idx)

        return X_values, feature_names, sorted(list(set(cat_indices)))

    def fit_transform(
        self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray, random_state: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fits encoder, calculates Ordered Target Statistics, and formats matrices for GPU/CPU execution.

        Returns:
        --------
        X_encoded : np.ndarray (float32)
            Data matrix with categorical columns encoded as integers.
        target_sums : np.ndarray (float32)
            Cumulative target sums matrix for each sample.
        counts : np.ndarray (int32)
            Cumulative category frequency counts matrix for each sample.
        """
        rng = np.random.default_rng(random_state)
        X_raw, self.feature_names_, self.categorical_indices_ = self._detect_categorical_columns(X)
        n_samples, n_features = X_raw.shape

        y_arr = np.asarray(y, dtype=np.float32)
        y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        if y_std < 1e-6:
            y_std = 1.0
        # In standardized Z-score target space, the global prior mean is 0.0
        self.prior = 0.0

        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)
        target_sums = np.zeros((n_samples, n_features), dtype=np.float32)
        counts = np.zeros((n_samples, n_features), dtype=np.int32)

        # 1. Process Numeric Columns (Automatic Z-Score Normalization for Oblique Stability)
        num_indices = [i for i in range(n_features) if i not in self.categorical_indices_]
        for num_idx in num_indices:
            col_vals = X_raw[:, num_idx]
            try:
                num_arr = col_vals.astype(np.float32)
            except (ValueError, TypeError):
                num_arr = pd.to_numeric(pd.Series(col_vals), errors='coerce').values.astype(np.float32)

            if self.scale_numeric:
                mean_val = float(np.nanmean(num_arr))
                std_val = float(np.nanstd(num_arr))
                if std_val < 1e-6:
                    std_val = 1.0
                self.numeric_means_[num_idx] = mean_val
                self.numeric_stds_[num_idx] = std_val
                X_encoded[:, num_idx] = (num_arr - mean_val) / std_val
            else:
                X_encoded[:, num_idx] = num_arr


        # 2. CatBoost Ordered Target Encoding on Categorical Columns
        # Draw random permutation to establish temporal ordering and prevent target leakage
        permutation = rng.permutation(n_samples)
        inverse_perm = np.argsort(permutation)

        X_permuted = X_raw[permutation]
        y_permuted = ((y_arr[permutation] - y_mean) / y_std).astype(np.float32)

        self.category_mappings_ = {}
        self.global_category_stats_ = {}

        for cat_idx in self.categorical_indices_:
            raw_col_perm = X_permuted[:, cat_idx]

            # Handle missing categorical values as a distinct '__MISSING__' category
            str_col = np.where(pd.isna(raw_col_perm), "__MISSING__", raw_col_perm.astype(str))

            # Map unique strings to integer codes
            unique_cats, mapped_col_perm = np.unique(str_col, return_inverse=True)
            self.category_mappings_[cat_idx] = {cat: code for code, cat in enumerate(unique_cats)}

            n_unique = len(unique_cats)
            running_sums = np.zeros(n_unique, dtype=np.float32)
            running_counts = np.zeros(n_unique, dtype=np.int32)

            col_tsum_perm = np.zeros(n_samples, dtype=np.float32)
            col_cnt_perm = np.zeros(n_samples, dtype=np.int32)

            # Online Ordered Progression (CatBoost online statistics)
            for i in range(n_samples):
                c_id = mapped_col_perm[i]
                # Current sample receives history prior to its appearance
                col_tsum_perm[i] = running_sums[c_id]
                col_cnt_perm[i] = running_counts[c_id]

                # Update running state for subsequent samples
                running_sums[c_id] += y_permuted[i]
                running_counts[c_id] += 1

            # Normalize scale so smoothed categorical statistic has unit variance (isotropic with numeric Z-scores)
            smoothed_est = col_tsum_perm / (col_cnt_perm + 1.0)
            est_std = float(np.std(smoothed_est))
            if est_std > 1e-6:
                col_tsum_perm /= est_std
                running_sums /= est_std

            # Restore original dataset row order via inverse permutation
            X_encoded[:, cat_idx] = mapped_col_perm[inverse_perm].astype(np.float32)
            target_sums[:, cat_idx] = col_tsum_perm[inverse_perm]
            counts[:, cat_idx] = col_cnt_perm[inverse_perm]

            # Store global statistics for inference
            self.global_category_stats_[cat_idx] = {
                'sums': running_sums,
                'counts': running_counts
            }

        self.is_fitted_ = True
        return X_encoded, target_sums, counts

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Transforms unseen test data during inference.
        Uses global statistics learned during training. Unseen categories are safely assigned prior stats.
        """
        if not self.is_fitted_:
            raise RuntimeError("Encoder must be fitted via fit_transform before calling transform.")

        if isinstance(X, pd.DataFrame):
            X_raw = X.values
        else:
            X_raw = np.asarray(X)

        n_samples, n_features = X_raw.shape
        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)
        target_sums = np.zeros((n_samples, n_features), dtype=np.float32)
        counts = np.zeros((n_samples, n_features), dtype=np.int32)

        # Numeric Columns
        num_indices = [i for i in range(n_features) if i not in self.categorical_indices_]
        for num_idx in num_indices:
            col_vals = X_raw[:, num_idx]
            try:
                num_arr = col_vals.astype(np.float32)
            except (ValueError, TypeError):
                num_arr = pd.to_numeric(pd.Series(col_vals), errors='coerce').values.astype(np.float32)

            if self.scale_numeric and num_idx in self.numeric_means_:
                mean_val = self.numeric_means_[num_idx]
                std_val = self.numeric_stds_[num_idx]
                X_encoded[:, num_idx] = (num_arr - mean_val) / std_val
            else:
                X_encoded[:, num_idx] = num_arr


        # Categorical Columns (Mapping with Global Statistics)
        for cat_idx in self.categorical_indices_:
            raw_col = X_raw[:, cat_idx]
            str_col = np.where(pd.isna(raw_col), "__MISSING__", raw_col.astype(str))

            mapping = self.category_mappings_[cat_idx]
            stats = self.global_category_stats_[cat_idx]
            g_sums = stats['sums']
            g_counts = stats['counts']

            col_encoded = np.zeros(n_samples, dtype=np.float32)
            col_tsum = np.zeros(n_samples, dtype=np.float32)
            col_cnt = np.zeros(n_samples, dtype=np.int32)

            for i in range(n_samples):
                val_str = str_col[i]
                if val_str in mapping:
                    c_id = mapping[val_str]
                    col_encoded[i] = float(c_id)
                    col_tsum[i] = g_sums[c_id]
                    col_cnt[i] = g_counts[c_id]
                else:
                    # Out-of-Vocabulary Category: assign zero counts and prior fallback
                    col_encoded[i] = -1.0
                    col_tsum[i] = 0.0
                    col_cnt[i] = 0

            X_encoded[:, cat_idx] = col_encoded
            target_sums[:, cat_idx] = col_tsum
            counts[:, cat_idx] = col_cnt

        return X_encoded, target_sums, counts

    @property
    def categorical_features(self) -> List[int]:
        """Backward compatibility property returning list of categorical column indices."""
        return self.categorical_indices_
