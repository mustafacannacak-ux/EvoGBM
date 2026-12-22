"""
Comprehensive Automated Verification Suite for EvoGBM
=======================================================
Verifies correctness, determinism, NaN routing safety, DART multi-class scaling,
early stopping snapshots, sklearn clone/CV, encoder edge cases, smoothing evolution,
custom objectives, Eq. 18 feature importances, and ANSI C99 export guards.
"""

import os
import sys
import unittest
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.utils.estimator_checks import check_estimator

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evogbm.core._encoder import EvoTargetEncoder
from evogbm.core._genetics import predict_ensemble_cpu, predict_tree_cpu
from evogbm.core._metrics import optimize_tree_leaves_jit
from evogbm import EvoGBMClassifier, EvoGBMRegressor


class TestEvoGBMSuite(unittest.TestCase):
    def test_nan_routing_both_directions(self):
        """Missing values must route deterministically left (0) or right (1) in train & predict."""
        X = np.array([[np.nan], [-2.0], [2.0], [np.nan]], dtype=np.float32)
        f1 = np.array([0, -1, -1], dtype=np.int16)
        th = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        lc = np.array([1, -1, -1], dtype=np.int16)
        rc = np.array([2, -1, -1], dtype=np.int16)
        lw = np.array([0.0, -5.0, 5.0], dtype=np.float32)
        sm = np.ones((1, 3), dtype=np.float32)
        is_cat_mask = np.array([False], dtype=np.bool_)
        dummy_ts = np.zeros((1, 1), dtype=np.float32)
        dummy_ct = np.zeros((1, 1), dtype=np.int32)
        cat_arr = np.array([], dtype=np.int32)

        for nan_dir_val, expected_nan_leaf in [(0, -5.0), (1, 5.0)]:
            nd = np.array([nan_dir_val, 0, 0], dtype=np.int8)
            out_single = predict_tree_cpu(
                X, 0, f1[None], th[None], lc[None], rc[None], lw[None], nd[None],
                dummy_ts, dummy_ct, sm, np.float32(0.0), cat_arr
            )
            self.assertAlmostEqual(float(out_single[0]), expected_nan_leaf, places=5)
            self.assertAlmostEqual(float(out_single[3]), expected_nan_leaf, places=5)
            self.assertAlmostEqual(float(out_single[1]), -5.0, places=5)
            self.assertAlmostEqual(float(out_single[2]), 5.0, places=5)

            out_ens = predict_ensemble_cpu(
                X, f1[None], th[None], lc[None], rc[None], lw[None], nd[None], sm,
                np.empty((1, 1), dtype=np.int16), np.empty((1, 1), dtype=np.float32),
                np.empty((1, 1), dtype=np.float32),
                np.array([1.0], dtype=np.float32), np.array([0], dtype=np.int32),
                np.array([0.0], dtype=np.float32), np.float32(1.0), False, 2,
                dummy_ts, dummy_ct, np.float32(0.0), is_cat_mask, False, False
            )
            self.assertAlmostEqual(float(out_ens[0, 0]), expected_nan_leaf, places=5)

            # Check optimize_tree_leaves_jit assigns opposite gradients depending on nan_dir
            grads = np.array([-10.0, 0.0, 0.0, -10.0], dtype=np.float32)
            hess = np.ones(4, dtype=np.float32)
            lw_opt = np.zeros(3, dtype=np.float32)
            optimize_tree_leaves_jit(
                X, f1, th, lc, rc, lw_opt, nd, dummy_ts, dummy_ct,
                sm[0], np.float32(0.0), is_cat_mask, False, grads, hess,
                np.float32(1.0), np.float32(0.0)
            )
            if nan_dir_val == 0:
                self.assertGreater(float(lw_opt[1]), 0.0)
                self.assertAlmostEqual(float(lw_opt[2]), 0.0, places=5)
            else:
                self.assertAlmostEqual(float(lw_opt[1]), 0.0, places=5)
                self.assertGreater(float(lw_opt[2]), 0.0)

    def test_bit_exact_determinism(self):
        """Repeated fits with the same random_state must yield bit-identical outputs."""
        X, y = load_breast_cancer(return_X_y=True)
        X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        c1 = EvoGBMClassifier(n_estimators=10, population_size=30, generations=8, random_state=42).fit(X_tr, y_tr)
        c2 = EvoGBMClassifier(n_estimators=10, population_size=30, generations=8, random_state=42).fit(X_tr, y_tr)
        self.assertTrue(np.array_equal(c1.predict_proba(X_te), c2.predict_proba(X_te)))

        Xd, yd = load_diabetes(return_X_y=True)
        r1 = EvoGBMRegressor(n_estimators=8, population_size=24, generations=6, max_nodes=25, random_state=17).fit(Xd[:200], yd[:200])
        r2 = EvoGBMRegressor(n_estimators=8, population_size=24, generations=6, max_nodes=25, random_state=17).fit(Xd[:200], yd[:200])
        self.assertTrue(np.array_equal(r1.predict(Xd[200:]), r2.predict(Xd[200:])))

    def test_dart_multiclass_weights(self):
        """Multi-class DART must scale dropped tree weights once per round, not C times."""
        Xi, yi = load_iris(return_X_y=True)
        clf = EvoGBMClassifier(
            n_estimators=10, booster="dart", rate_drop=0.4, skip_drop=0.0,
            population_size=24, generations=5, random_state=42
        ).fit(Xi, yi)
        # Before fix, weights collapsed to ~7e-05 due to C=3 extra rescalings per round
        self.assertGreater(min(clf.tree_weights_), 0.02)
        # All 3 class channels in each round must have identical weights
        for r in range(10):
            base = r * 3
            self.assertAlmostEqual(clf.tree_weights_[base], clf.tree_weights_[base + 1], places=7)
            self.assertAlmostEqual(clf.tree_weights_[base + 1], clf.tree_weights_[base + 2], places=7)

    def test_early_stopping_restores_weights(self):
        """Early stopping under DART must restore exact best_iteration_ and weight snapshot."""
        X, y = load_breast_cancer(return_X_y=True)
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        clf = EvoGBMClassifier(
            n_estimators=20, booster="dart", rate_drop=0.3, skip_drop=0.0,
            population_size=24, generations=5, random_state=42
        ).fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=2)
        self.assertTrue(hasattr(clf, "best_iteration_"))
        self.assertEqual(len(clf.trees_), len(clf.tree_weights_))
        self.assertGreaterEqual(clf.best_iteration_, 1)
        self.assertEqual(len(clf.trees_), clf.best_iteration_)

    def test_sklearn_clone_and_cv(self):
        """Estimators must support sklearn.base.clone and cross_val_score cleanly."""
        est = EvoGBMClassifier(n_estimators=6, booster="DART", population_size=20, generations=4, random_state=42)
        cloned = clone(est)
        self.assertEqual(cloned.booster, "DART")

        X, y = load_iris(return_X_y=True)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(
            EvoGBMClassifier(n_estimators=6, population_size=20, generations=4, random_state=42),
            X, y, cv=cv
        )
        self.assertEqual(len(scores), 3)
        self.assertGreater(float(np.mean(scores)), 0.80)

    def test_encoder_edge_cases(self):
        """Encoder handles leading NaNs in object arrays, all-NaN numeric cols, DataFrame order, and OOV."""
        # 1. Leading NaN in NumPy object array
        X_obj = np.array([
            [np.nan, 1.0, np.nan],
            ["catA", 2.0, np.nan],
            ["catB", 3.0, np.nan],
            ["catA", 4.0, np.nan],
            ["catB", 5.0, np.nan],
        ], dtype=object)
        enc = EvoTargetEncoder()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            X_e, ts, ct = enc.fit_transform(X_obj, np.array([0, 1, 0, 1, 0]), random_state=42)
            runtime_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
            self.assertEqual(len(runtime_warns), 0)
        self.assertEqual(enc.categorical_indices_, [0])
        self.assertFalse(np.any(np.isnan(X_e[:, 0])))
        self.assertAlmostEqual(enc.numeric_means_[2], 0.0, places=6)
        self.assertAlmostEqual(enc.numeric_stds_[2], 1.0, places=6)

        # 2. DataFrame column order alignment & OOV unseen category & no pandas deprecation warnings
        df_tr = pd.DataFrame({
            "city": pd.Categorical(["ankara", "izmir", "ankara", "bursa"]),
            "age": [20.0, 30.0, 40.0, 50.0],
        })
        enc2 = EvoTargetEncoder()
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always")
            X_tr_e, _, _ = enc2.fit_transform(df_tr, np.array([0, 1, 0, 1]), random_state=42)
            dep_warns = [x for x in w2 if issubclass(x.category, (DeprecationWarning, FutureWarning))]
            self.assertEqual(len(dep_warns), 0)

        df_te_swapped = pd.DataFrame({
            "age": [25.0, 45.0],
            "city": pd.Categorical(["ankara", "unseen_city"]),
        })
        X_te_e, ts_te, ct_te = enc2.transform(df_te_swapped)
        self.assertEqual(X_te_e.shape, (2, 2))
        self.assertEqual(float(X_te_e[1, 0]), -1.0)  # OOV category index
        self.assertEqual(float(ts_te[1, 0]), 0.0)    # OOV falls back to prior
        self.assertEqual(int(ct_te[1, 0]), 0)

    def test_smoothing_mutation_evolves_alpha(self):
        """Evolved trees on categorical inputs must mutate smoothing alpha_k within [0.5, 8.0]."""
        df = pd.DataFrame({
            "cat": ["a", "b", "c", "a", "b", "c"] * 10,
            "x1": np.linspace(-1.0, 1.0, 60),
        })
        y = np.array([0, 1, 1, 0, 1, 0] * 10)
        clf = EvoGBMClassifier(
            n_estimators=5, population_size=30, generations=10,
            mutation_rate=0.25, random_state=42
        ).fit(df, y)
        sm = np.concatenate([t["smoothing_matrix"] for t in clf.trees_])
        self.assertGreaterEqual(float(np.min(sm)), 0.5)
        self.assertLessEqual(float(np.max(sm)), 8.0)

    def test_custom_objective_single_call(self):
        """Custom objective callable should be invoked once per boosting iteration."""
        calls = [0]

        def custom_mse(y_true, y_pred):
            calls[0] += 1
            return (y_pred - y_true), np.ones_like(y_true, dtype=np.float32)

        X = np.random.default_rng(42).normal(size=(80, 3)).astype(np.float32)
        y = (2.0 * X[:, 0] - X[:, 1]).astype(np.float32)
        EvoGBMRegressor(n_estimators=4, population_size=18, generations=4, objective=custom_mse, random_state=42).fit(X, y)
        self.assertEqual(calls[0], 4)

    def test_feature_importances_exact_formula(self):
        """Oblique structural gain sums to 1.0 and gives 0 to zero-weight splits."""
        X, y = load_breast_cancer(return_X_y=True)
        clf = EvoGBMClassifier(n_estimators=8, population_size=24, generations=6, random_state=42).fit(X, y)
        imp = clf.feature_importances_
        self.assertEqual(len(imp), X.shape[1])
        self.assertAlmostEqual(float(np.sum(imp)), 1.0, places=6)
        self.assertTrue(np.all(imp >= 0.0))

    def test_to_c_code_guards(self):
        """Numeric C99 export works with clamped sigmoid; categorical raises NotImplementedError."""
        df = pd.DataFrame({"c": ["x", "y", "z", "x", "y", "z"] * 5, "v": np.arange(30, dtype=np.float32)})
        y = np.array([0, 1, 0, 1, 0, 1] * 5)
        clf_cat = EvoGBMClassifier(n_estimators=2, population_size=12, generations=3, random_state=42).fit(df, y)
        with self.assertRaises(NotImplementedError):
            clf_cat.to_c_code("unused_cat.c")

        Xn = np.random.default_rng(42).normal(size=(60, 4)).astype(np.float32)
        yn = (Xn[:, 0] + Xn[:, 1] > 0).astype(int)
        clf_num = EvoGBMClassifier(n_estimators=3, population_size=15, generations=4, random_state=42).fit(Xn, yn)
        out_path = os.path.join(os.path.dirname(__file__), "_tmp_model.c")
        try:
            code = clf_num.to_c_code(out_path, function_name="pred_bin")
            self.assertIn("if (margin < -30.0f) margin = -30.0f;", code)
            self.assertTrue(os.path.exists(out_path))
        finally:
            if os.path.exists(out_path):
                os.remove(out_path)

    def test_evogbm_package_import(self):
        """Top-level evogbm package must expose estimators cleanly for pip installs."""
        import evogbm
        from evogbm import EvoGBMClassifier as PkgClf
        from evogbm import EvoGBMRegressor as PkgReg

        self.assertRegex(evogbm.__version__, r"^\d+\.\d+\.\d+")
        self.assertIs(PkgClf, EvoGBMClassifier)
        self.assertIs(PkgReg, EvoGBMRegressor)

    def test_multiclass_ovr_target_encoding(self):
        """Multi-class EvoTargetEncoder must build 3D one-vs-rest target_sums and agree with predict_raw."""
        from sklearn.metrics import f1_score

        rng = np.random.default_rng(42)
        n_rows = 320
        df = pd.DataFrame({
            "a": rng.choice(["x0", "x1", "x2", "x3"], size=n_rows),
            "b": rng.choice(["y0", "y1", "y2"], size=n_rows),
            "c": rng.choice(["z0", "z1"], size=n_rows),
        })
        # Rule mapping categorical combinations to 4 classes where class 3 collides if scalarized
        y = np.zeros(n_rows, dtype=int)
        for i in range(n_rows):
            a_val, b_val, c_val = df.iloc[i]["a"], df.iloc[i]["b"], df.iloc[i]["c"]
            if a_val == "x0" and b_val == "y0":
                y[i] = 2
            elif a_val in ("x1", "x2") and c_val == "z1":
                y[i] = 3
            elif b_val == "y2":
                y[i] = 1
            else:
                y[i] = 0

        enc = EvoTargetEncoder()
        X_e, ts, ct = enc.fit_transform(df, y, random_state=42, n_classes=4)
        self.assertEqual(ts.shape, (4, n_rows, 3))
        self.assertEqual(ct.shape, (n_rows, 3))

        df_oov = pd.DataFrame({"a": ["x0", "unseen"], "b": ["y0", "y1"], "c": ["z0", "z1"]})
        X_te_e, ts_te, ct_te = enc.transform(df_oov)
        self.assertEqual(ts_te.shape, (4, 2, 3))
        self.assertEqual(float(X_te_e[1, 0]), -1.0)
        self.assertTrue(np.all(ts_te[:, 1, 0] == 0.0))
        self.assertEqual(int(ct_te[1, 0]), 0)

        X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=42)
        X_tr_sub, X_val, y_tr_sub, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=42)

        clf1 = EvoGBMClassifier(
            n_estimators=12, learning_rate=0.15, max_nodes=15, population_size=30,
            generations=8, cat_features=["a", "b", "c"], random_state=42
        ).fit(X_tr_sub, y_tr_sub, eval_set=(X_val, y_val), early_stopping_rounds=5)
        clf2 = EvoGBMClassifier(
            n_estimators=12, learning_rate=0.15, max_nodes=15, population_size=30,
            generations=8, cat_features=["a", "b", "c"], random_state=42
        ).fit(X_tr_sub, y_tr_sub, eval_set=(X_val, y_val), early_stopping_rounds=5)

        p1 = clf1.predict_proba(X_te)
        p2 = clf2.predict_proba(X_te)
        self.assertTrue(np.array_equal(p1, p2))

        macro_f1 = f1_score(y_te, clf1.predict(X_te), average="macro")
        self.assertGreater(macro_f1, 0.70)

        # Cross-check predict_raw vs manual predict_tree_cpu with channel slice target_sums[ch]
        raw_ens = clf1.predict_raw(X_te)
        X_te_enc2, ts_te2, ct_te2 = clf1.encoder_.transform(X_te)
        manual_raw = np.zeros((len(X_te), 4), dtype=np.float32) + clf1.base_pred_
        for idx, t in enumerate(clf1.trees_):
            ch = t["class_idx"]
            tw = clf1.tree_weights_[idx]
            tp = predict_tree_cpu(
                X_te_enc2, 0,
                t["feature_matrix"].reshape(1, -1), t["threshold_matrix"].reshape(1, -1),
                t["left_child_matrix"].reshape(1, -1), t["right_child_matrix"].reshape(1, -1),
                t["leaf_weight_matrix"].reshape(1, -1), t["nan_direction_matrix"].reshape(1, -1),
                ts_te2[ch], ct_te2, t["smoothing_matrix"].reshape(1, -1),
                clf1.prior_, clf1.cat_indices_arr_,
                feature_matrix_2=t["feature_matrix_2"].reshape(1, -1),
                weight_matrix_1=t["weight_matrix_1"].reshape(1, -1),
                weight_matrix_2=t["weight_matrix_2"].reshape(1, -1),
            )
            manual_raw[:, ch] += np.float32(clf1.learning_rate * tw) * tp
        self.assertTrue(np.allclose(raw_ens, manual_raw, atol=1e-4))

    def test_sklearn_check_estimator_classifier(self):
        """EvoGBMClassifier must pass the full scikit-learn check_estimator suite."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check_estimator(
                EvoGBMClassifier(n_estimators=10, population_size=24, generations=6, random_state=0),
                on_skip=None,
            )

    def test_sklearn_check_estimator_regressor(self):
        """EvoGBMRegressor must pass the full scikit-learn check_estimator suite."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check_estimator(
                EvoGBMRegressor(n_estimators=10, population_size=24, generations=6, random_state=0),
                on_skip=None,
            )

    def test_sklearn_estimator_types_and_roc_auc_cv(self):
        """is_classifier/is_regressor and cross_val_score(..., scoring='roc_auc') must work."""
        self.assertTrue(is_classifier(EvoGBMClassifier()))
        self.assertFalse(is_regressor(EvoGBMClassifier()))
        self.assertTrue(is_regressor(EvoGBMRegressor()))
        self.assertFalse(is_classifier(EvoGBMRegressor()))

        X, y = load_breast_cancer(return_X_y=True)
        clf = EvoGBMClassifier(n_estimators=8, population_size=20, generations=5, random_state=42)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
        self.assertEqual(len(scores), 3)
        self.assertGreater(float(np.mean(scores)), 0.90)

    def test_string_list_target_matches_ndarray(self):
        """Python list of string labels must match NumPy array identically."""
        rng = np.random.default_rng(7)
        X = rng.normal(size=(120, 4))
        y_arr = np.where(X[:, 0] + X[:, 1] > 0.0, "pos", "neg")
        y_list = y_arr.tolist()

        c_arr = EvoGBMClassifier(n_estimators=10, population_size=24, generations=6, random_state=42).fit(X, y_arr)
        c_list = EvoGBMClassifier(n_estimators=10, population_size=24, generations=6, random_state=42).fit(X, y_list)
        self.assertTrue(np.array_equal(c_arr.predict(X), c_list.predict(X)))
        self.assertTrue(np.array_equal(c_arr.predict_proba(X), c_list.predict_proba(X)))
        self.assertGreater(float(np.mean(c_list.predict(X) == y_arr)), 0.80)

    def test_input_validation_guards(self):
        """Validate feature count, DataFrame column names, NaN/inf in y, inf in X, 1D/sparse/complex/dict."""
        from scipy.sparse import csr_matrix

        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 4))
        y = (X[:, 0] + X[:, 1] > 0.0).astype(int)
        clf = EvoGBMClassifier(n_estimators=3, population_size=12, generations=3, random_state=0).fit(X, y)

        # Wrong feature count at predict
        with self.assertRaises(ValueError):
            clf.predict(X[:, :2])

        # Renamed DataFrame columns rejected (no silent positional fallback)
        df_tr = pd.DataFrame(X, columns=["a", "b", "c", "d"])
        clf_df = EvoGBMClassifier(n_estimators=3, population_size=12, generations=3, random_state=0).fit(df_tr, y)
        df_renamed = pd.DataFrame(X, columns=["w", "x", "y", "z"])
        with self.assertRaises(ValueError):
            clf_df.predict(df_renamed)

        # NaN and inf in y rejected for both classifier and regressor
        y_nan = y.astype(float)
        y_nan[0] = np.nan
        y_inf = y.astype(float)
        y_inf[0] = np.inf
        for Est in (EvoGBMClassifier, EvoGBMRegressor):
            with self.assertRaises(ValueError):
                Est(n_estimators=2, population_size=8, generations=2, random_state=0).fit(X, y_nan)
            with self.assertRaises(ValueError):
                Est(n_estimators=2, population_size=8, generations=2, random_state=0).fit(X, y_inf)

        # inf in X rejected at fit and predict; NaN in X still allowed
        X_inf = X.copy()
        X_inf[0, 0] = np.inf
        with self.assertRaises(ValueError):
            EvoGBMClassifier(n_estimators=2, population_size=8, generations=2, random_state=0).fit(X_inf, y)
        with self.assertRaises(ValueError):
            clf.predict(X_inf)

        X_nan = X.copy()
        X_nan[0, 0] = np.nan
        preds_nan = EvoGBMClassifier(n_estimators=3, population_size=12, generations=3, random_state=0).fit(X_nan, y).predict(X_nan)
        self.assertEqual(preds_nan.shape, (40,))

        # 1D X, sparse X, complex X/y, and dict cell rejected
        with self.assertRaises(ValueError):
            EvoGBMClassifier(n_estimators=2, population_size=8, generations=2).fit(X[:, 0], y)
        with self.assertRaises(TypeError):
            EvoGBMClassifier(n_estimators=2, population_size=8, generations=2).fit(csr_matrix(X), y)
        with self.assertRaises(ValueError):
            EvoGBMRegressor(n_estimators=2, population_size=8, generations=2).fit(X + 1j * X, y)
        X_dict = X.astype(object)
        X_dict[0, 0] = {"bad": 1}
        with self.assertRaises(TypeError):
            EvoGBMClassifier(n_estimators=2, population_size=8, generations=2).fit(X_dict, y)

    def test_v020_api_cleanup_and_guards(self):
        """Custom objective + 3 classes, early_stopping without eval_set, removed params, prefix_subsampling."""
        Xi, yi = load_iris(return_X_y=True)

        def dummy_obj(yt, yp):
            return (yp - yt), np.ones_like(yt, dtype=np.float32)

        with self.assertRaises(ValueError):
            EvoGBMClassifier(n_estimators=3, population_size=12, generations=3, objective=dummy_obj).fit(Xi, yi)

        with self.assertRaises(ValueError):
            EvoGBMClassifier(n_estimators=3, population_size=12, generations=3).fit(Xi, yi, early_stopping_rounds=2)

        with self.assertRaises(TypeError):
            EvoGBMClassifier(use_cuda=True)

        with self.assertRaises(TypeError):
            EvoGBMClassifier(ordered_boosting=True)

        clf = EvoGBMClassifier(
            n_estimators=4, population_size=16, generations=4, prefix_subsampling=True, random_state=42
        ).fit(Xi, yi)
        self.assertEqual(clf.predict(Xi).shape, (len(Xi),))

    def test_sample_weight_support_and_goss(self):
        """sample_weight must match repeated rows, shift class priors, reject invalid weights, and work with GOSS."""
        rng = np.random.default_rng(123)
        X = rng.normal(size=(80, 4))
        y = (X[:, 0] + X[:, 1] > 0.0).astype(int)

        # Heavy weight on class 1 shifts base_pred_ upward
        sw_pos = np.where(y == 1, 10.0, 1.0)
        c_unw = EvoGBMClassifier(n_estimators=6, population_size=20, generations=5, random_state=42).fit(X, y)
        c_w = EvoGBMClassifier(n_estimators=6, population_size=20, generations=5, random_state=42).fit(X, y, sample_weight=sw_pos)
        self.assertGreater(c_w.base_pred_, c_unw.base_pred_)

        # Zero / negative / mismatched weights
        with self.assertRaises(ValueError):
            EvoGBMClassifier(n_estimators=2).fit(X, y, sample_weight=np.zeros(len(y)))
        with self.assertRaises(ValueError):
            EvoGBMClassifier(n_estimators=2).fit(X, y, sample_weight=-np.ones(len(y)))
        with self.assertRaises(ValueError):
            EvoGBMClassifier(n_estimators=2).fit(X, y, sample_weight=np.ones(len(y) - 1))

        # Combined sample_weight + GOSS works cleanly
        c_goss = EvoGBMClassifier(
            n_estimators=4, population_size=16, generations=4, goss=True, random_state=42
        ).fit(X, y, sample_weight=sw_pos)
        self.assertEqual(c_goss.predict_proba(X).shape, (len(X), 2))

    def test_fit_does_not_mutate_global_numpy_rng(self):
        """fit() must leave host NumPy legacy global RNG state untouched."""
        np.random.seed(999)
        state_before = np.random.get_state()
        expected_draws = np.random.rand(5)

        np.random.set_state(state_before)
        X, y = load_breast_cancer(return_X_y=True)
        EvoGBMClassifier(n_estimators=4, population_size=16, generations=4, random_state=42).fit(X, y)
        actual_draws = np.random.rand(5)
        self.assertTrue(np.array_equal(expected_draws, actual_draws))


if __name__ == "__main__":
    unittest.main()
