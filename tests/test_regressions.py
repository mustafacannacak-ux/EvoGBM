"""
Regression tests: the block-wise search kernel against the row-by-row reference,
and one test per bug fixed after 0.2.0.
"""

import ctypes
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evogbm import EvoGBMClassifier, EvoGBMRegressor, EvoTargetEncoder

SMALL = {"n_estimators": 5, "population_size": 16, "generations": 4, "random_state": 0}


def make_data(n=200, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


class TestSearchKernel(unittest.TestCase):
    def test_block_kernel_matches_row_by_row_reference(self):
        """Leaf weights and fitness must be bit-identical, incl. NaN, categoricals and weights."""
        from evogbm.core._evolver import PopulationEvolver, RoundData
        from evogbm.core._genetics import seed_numba_rng
        from evogbm.core._metrics import optimize_tree_leaves_jit

        rng = np.random.default_rng(3)
        n, d, n_cat = 2500, 6, 2  # more than two blocks of rows
        X = rng.normal(size=(n, d)).astype(np.float32)
        X[rng.random((n, d)) < 0.1] = np.nan
        sums = rng.normal(size=(n, d)).astype(np.float32)
        counts = rng.integers(0, 9, size=(n, d)).astype(np.float64)
        grad = rng.normal(size=n).astype(np.float32)
        hess = rng.random(n).astype(np.float32)
        weights = np.where(rng.random(n) < 0.3, 0.0, rng.random(n))

        for has_cat in (False, True):
            for sw in (None, weights):
                for oblique in (False, True):
                    for max_nodes in (7, 25):
                        slot = np.full(d, -1, dtype=np.int32)
                        if has_cat:
                            slot[:n_cat] = np.arange(n_cat)
                        seed_numba_rng(11)
                        est = EvoGBMClassifier(population_size=20, max_nodes=max_nodes, oblique=oblique)
                        trees = est._init_population(np.arange(d))
                        evolver = PopulationEvolver(trees, [], None, np.arange(d))
                        data = RoundData(
                            np.ascontiguousarray(X.T), slot,
                            np.ascontiguousarray(sums[:, :n_cat].T), np.ascontiguousarray(counts[:, :n_cat].T),
                            grad, hess, np.empty(0) if sw is None else sw,
                        )
                        fitness = evolver.evaluate(data, 0.0, 0.05, 1.0)
                        for t in range(20):
                            leaf = np.empty(max_nodes, dtype=np.float32)
                            second = {}
                            if oblique:
                                second = {
                                    "feature_row_2": trees["feature_matrix_2"][t],
                                    "weight_row_1": trees["weight_matrix_1"][t],
                                    "weight_row_2": trees["weight_matrix_2"][t],
                                }
                            expected, _ = optimize_tree_leaves_jit(
                                X, trees["feature_matrix"][t], trees["threshold_matrix"][t],
                                trees["left_child_matrix"][t], trees["right_child_matrix"][t], leaf,
                                trees["nan_direction_matrix"][t], sums, counts, trees["smoothing_matrix"][t],
                                np.float32(0.0), slot >= 0, has_cat, grad, hess,
                                np.float32(1.0), np.float32(0.05), sample_weights=sw, **second,
                            )
                            self.assertEqual(fitness[t], expected)
                            np.testing.assert_array_equal(trees["leaf_weight_matrix"][t], leaf)

    def test_elites_keep_their_fitness(self):
        """Skipping the re-evaluation of elites must not change any score."""
        from evogbm.core._evolver import PopulationEvolver, RoundData
        from evogbm.core._genetics import (
            NodeSplitMutation,
            ThresholdGaussianMutation,
            seed_numba_rng,
        )

        X, y = make_data(300)
        seed_numba_rng(5)
        est = EvoGBMClassifier(population_size=20)
        evolver = PopulationEvolver(
            est._init_population(np.arange(4)),
            [ThresholdGaussianMutation(0.2), NodeSplitMutation(0.2, 15, 4)], None, np.arange(4),
            elitism_ratio=0.3, mutation_rate=0.2,
        )
        data = RoundData(
            np.ascontiguousarray(X.T.astype(np.float32)), np.full(4, -1, dtype=np.int32),
            np.empty((0, 300), dtype=np.float32), np.empty((0, 300)),
            (0.5 - y).astype(np.float32), np.full(300, 0.25, dtype=np.float32), np.empty(0),
        )
        evolver._set_mutation_rate(0.2)
        evolver.evolve_generation(evolver.evaluate(data, 0.0, 0.05, 1.0))
        fast = evolver.evaluate(data, 0.0, 0.05, 1.0)
        evolver._elite_fitness = np.empty(0)
        np.testing.assert_array_equal(fast, evolver.evaluate(data, 0.0, 0.05, 1.0))

    def test_error_in_user_operator_is_not_retried(self):
        from evogbm.core._evolver import PopulationEvolver
        from evogbm.core._genetics import GeneticOperator

        calls = []

        class Broken(GeneticOperator):
            def apply(self, matrices, tree_idx, rng=None):
                calls.append(tree_idx)
                raise TypeError("bug in user code")

        trees = EvoGBMClassifier(population_size=8)._init_population(np.arange(3))
        with self.assertRaisesRegex(TypeError, "bug in user code"):
            PopulationEvolver(trees, [Broken()], None, np.arange(3)).evolve_generation(np.zeros(8))
        self.assertEqual(len(calls), 1)

    def test_sampled_rows_stay_one_feature_per_row_in_memory(self):
        """`X[:, rows]` comes back Fortran-ordered, which made the kernel stride through memory."""
        from evogbm.core._evolver import RoundData

        rng = np.random.default_rng(0)
        n, d = 500, 7
        data = RoundData(
            X_cols=rng.normal(size=(d, n)).astype(np.float32),
            cat_slot=np.full(d, -1, dtype=np.int32),
            target_sums=rng.normal(size=(2, n)).astype(np.float32),
            counts=rng.random((2, n)),
            gradients=rng.normal(size=n).astype(np.float32),
            hessians=rng.random(n).astype(np.float32),
            sample_weights=np.empty(0),
        )
        rows = rng.choice(n, 120, replace=False)
        part = data.take(rows, None)
        for name in ("X_cols", "target_sums", "counts"):
            sampled, original = getattr(part, name), getattr(data, name)
            self.assertTrue(sampled.flags.c_contiguous, name)
            self.assertEqual(sampled.dtype, original.dtype)
            np.testing.assert_array_equal(sampled, original[:, rows])


class TestFixedBugs(unittest.TestCase):
    def test_custom_binary_objective_returns_probabilities(self):
        """predict_proba returned raw margins, and predict cut them at 0.5 instead of 0."""
        X, y = make_data()

        def logloss(y_true, margin):
            p = 1.0 / (1.0 + np.exp(-margin))
            return p - y_true, np.maximum(p * (1.0 - p), 1e-6)

        clf = EvoGBMClassifier(**{**SMALL, "n_estimators": 40}, objective=logloss).fit(X, y)
        proba = clf.predict_proba(X)
        self.assertTrue(np.all((proba >= 0.0) & (proba <= 1.0)))
        np.testing.assert_array_equal(clf.predict(X), (clf.predict_raw(X) > 0).astype(int))

    def test_custom_objective_shape_is_checked(self):
        X, y = make_data()
        with self.assertRaisesRegex(ValueError, "Custom objective"):
            EvoGBMRegressor(**SMALL, objective=lambda t, p: (p[:5], p[:5])).fit(X, y)

    def test_best_round_restored_when_budget_runs_out(self):
        """The best round was only restored if the patience ran out before n_estimators."""
        X, y = make_data()
        for booster in ("gbtree", "dart"):
            clf = EvoGBMClassifier(**{**SMALL, "n_estimators": 15}, booster=booster, learning_rate=0.5)
            clf.fit(X[:100], y[:100], eval_set=(X[100:], 1 - y[100:]), early_stopping_rounds=50)
            self.assertLess(clf.best_iteration_, 15)
            self.assertEqual(len(clf.trees_), clf.best_iteration_)
            loss = clf.loss_fn_.loss((1 - y[100:]).astype(np.float32), clf.predict_raw(X[100:]))
            self.assertAlmostEqual(loss, min(clf.val_loss_history_), places=5)

    def test_refit_clears_best_iteration(self):
        X, y = make_data()
        clf = EvoGBMClassifier(**SMALL).fit(X, y, eval_set=(X, y))
        self.assertIsNone(clf.fit(X, y).best_iteration_)

    def test_set_params_after_fit_does_not_change_predictions(self):
        X, y = make_data()
        clf = EvoGBMClassifier(**SMALL).fit(X, y)
        expected = clf.predict_raw(X)
        clf.set_params(learning_rate=1.0, oblique=False, max_nodes=31)
        np.testing.assert_array_equal(clf.predict_raw(X), expected)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(clf)).predict_raw(X), expected)

    def test_integer_categories_survive_float_conversion(self):
        """Codes 0, 1, 2 became the unseen categories '0.0', '1.0', '2.0' in a float table."""
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"c": rng.integers(0, 3, 300), "z": rng.integers(0, 50, 300)})
        clf = EvoGBMClassifier(**SMALL, cat_features=["c"]).fit(df, (df["c"] == 1).astype(int))
        expected = clf.predict_proba(df)
        np.testing.assert_array_equal(clf.predict_proba(df.astype(float)), expected)
        np.testing.assert_array_equal(clf.predict_proba(df.astype({"c": "Int64"})), expected)

    def test_cat_features_are_never_ignored_silently(self):
        X, y = make_data()
        X[:, 1] = np.round(X[:, 1])
        clf = EvoGBMClassifier(**SMALL, cat_features=np.array([1])).fit(X, y)
        self.assertEqual(clf.cat_indices_arr_.tolist(), [1])
        for bad in ([7], [-1], ["name"], [1.5]):
            with self.assertRaises(ValueError):
                EvoGBMClassifier(**SMALL, cat_features=bad).fit(X, y)
        with self.assertRaisesRegex(ValueError, "not found"):
            EvoGBMClassifier(**SMALL, cat_features=["nope"]).fit(pd.DataFrame(X), y)

    def test_fractional_weights_keep_category_counts(self):
        """Weighted category counts were rounded, i.e. zero for weights summing to one."""
        df = pd.DataFrame({"c": list("abc") * 100})
        y = np.tile([0, 1, 0], 100)
        _, _, unit = EvoTargetEncoder().fit_transform(df, y, random_state=0, sample_weight=np.ones(300))
        _, _, tiny = EvoTargetEncoder().fit_transform(df, y, random_state=0, sample_weight=np.full(300, 1 / 300))
        np.testing.assert_allclose(tiny * 300, unit, atol=1e-9)

    def test_subsample_on_tiny_data(self):
        X, y = make_data()
        clf = EvoGBMClassifier(**SMALL, subsample=0.5).fit(X[:8], y[:8])
        self.assertEqual(clf.predict(X[:8]).shape, (8,))

    def test_more_features_than_int16(self):
        """Feature ids were stored as int16; above 32767 they went negative and crashed."""
        X = np.zeros((40, 66000), dtype=np.float32)
        X[:, -1] = np.linspace(-1, 1, 40)
        clf = EvoGBMClassifier(**SMALL).fit(X, (X[:, -1] > 0).astype(int))
        used = np.concatenate([t["feature_matrix"] for t in clf.trees_])
        self.assertGreater(used.max(), 32767)
        self.assertGreaterEqual(used.min(), -1)

    def test_invalid_hyperparameters_are_rejected(self):
        X, y = make_data()
        bad = {
            "n_estimators": 0, "generations": 0, "population_size": 0, "max_nodes": 1,
            "learning_rate": 0.0, "subsample": 1.5, "colsample_bytree": 0.0, "elitism_ratio": 2.0,
            "lambda_reg": -1.0, "mutation_rate": "high", "smoothing_bounds": (0.0, 8.0), "booster": "rf",
        }
        for name, value in bad.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                EvoGBMClassifier(**{**SMALL, name: value}).fit(X, y)

    def test_random_state_instance(self):
        X, y = make_data()
        fits = [
            EvoGBMClassifier(**{**SMALL, "random_state": np.random.RandomState(4)}).fit(X, y).predict_raw(X)
            for _ in range(2)
        ]
        np.testing.assert_array_equal(*fits)

    def test_large_tables_take_the_same_values_as_small_ones(self):
        """The parallel standardization kernel must agree with the NumPy path, incl. NaN and inf checks."""
        X, y = make_data(60_000)
        X[::7, 2] = np.nan
        clf = EvoGBMClassifier(**SMALL).fit(X[:500], y[:500])
        expected = np.concatenate([clf.predict_raw(part) for part in np.split(X, 60)])
        np.testing.assert_array_equal(clf.predict_raw(X), expected)
        np.testing.assert_array_equal(clf.predict_raw(np.asfortranarray(X)), expected)
        for bad in (np.inf, 1e300):
            X[-1, 0] = bad
            with self.assertRaisesRegex(ValueError, "infinity"):
                clf.predict(X)

    def test_datetime_columns_are_rejected(self):
        df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=40), "x": np.arange(40.0)})
        with self.assertRaises(TypeError):
            EvoGBMClassifier(**SMALL).fit(df, np.arange(40) % 2)


class TestCExport(unittest.TestCase):
    def test_function_name_is_validated(self):
        X, y = make_data()
        clf = EvoGBMClassifier(**SMALL).fit(X, y)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            clf.to_c_code(os.path.join(tmp, "m.c"), function_name="bad name")

    @unittest.skipUnless(shutil.which("gcc"), "gcc not available")
    def test_compiled_model_matches_python_exactly(self):
        """Eight fixed decimals lost small standard deviations, thresholds and leaf values."""
        X, _ = make_data(400)
        X = (X * [1e-6, 1.0, 1.0, 1e6]).astype(np.float32)
        X[::17, 1] = np.nan
        y = np.nan_to_num(X[:, 0] * 0.1 + X[:, 1] * 1e-7)
        reg = EvoGBMRegressor(**{**SMALL, "n_estimators": 20}).fit(X, y)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            source, binary = os.path.join(tmp, "m.c"), os.path.join(tmp, "m.dll")
            reg.to_c_code(source, function_name="predict_row")
            subprocess.run(["gcc", "-O2", "-std=c99", "-shared", "-fPIC", "-o", binary, source, "-lm"], check=True)
            func = ctypes.CDLL(binary).predict_row
            func.restype = ctypes.c_float
            float_p = ctypes.POINTER(ctypes.c_float)
            got = np.array([func(row.copy().ctypes.data_as(float_p)) for row in X], dtype=np.float32)
        np.testing.assert_array_equal(got, reg.predict(X))


if __name__ == "__main__":
    unittest.main()
