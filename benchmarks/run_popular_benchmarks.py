"""
EvoBoost Multi-Dataset 5-Fold Cross-Validation Benchmark Suite
==============================================================

Executes leak-free 5-fold cross-validation across 7 binary classification
benchmarks and 2 continuous regression benchmarks with 100% matched learning
rates, ensemble sizes, and warm-JIT timings, plus Friedman rank tests.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
)
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from models import EvoBoostClassifier, EvoBoostRegressor
from xgboost import XGBClassifier, XGBRegressor


def get_titanic_dataset():
    titanic = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df = titanic.frame.drop(["name", "ticket", "cabin", "boat", "body", "home.dest"], axis=1)
    df = df.dropna(subset=["survived"])
    y = df["survived"].astype(int).values
    X = df.drop("survived", axis=1)
    X["sex"] = X["sex"].astype(str)
    X["embarked"] = X["embarked"].astype(str)
    return X.values, y, [1, 6], "classification"


def get_german_credit_dataset():
    credit = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df = credit.frame
    y = (df["class"] == "good").astype(int).values
    X = df.drop("class", axis=1)
    cat_cols = []
    for i, c in enumerate(X.columns):
        if X[c].dtype == "object" or str(X[c].dtype) == "category":
            X[c] = X[c].astype(str)
            cat_cols.append(i)
    return X.values, y, cat_cols, "classification"


def get_breast_cancer_dataset():
    cancer = load_breast_cancer()
    return cancer.data.astype(np.float32), cancer.target, None, "classification"


def get_synthetic_xor_dataset(n_samples=1200, noise=0.08, random_state=42):
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2.5, 2.5, size=(n_samples, 2)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y, None, "classification"


def get_pima_diabetes_dataset():
    diabetes = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = diabetes.frame
    y = (df["class"] == "tested_positive").astype(int).values
    X = df.drop("class", axis=1).values.astype(np.float32)
    return X, y, None, "classification"


def get_banknote_dataset():
    banknote = fetch_openml("banknote-authentication", version=1, as_frame=True, parser="auto")
    df = banknote.frame
    y = (df["Class"].astype(str) == "2").astype(int).values
    X = df.drop("Class", axis=1).values.astype(np.float32)
    return X, y, None, "classification"


def get_ionosphere_dataset():
    iono = fetch_openml("ionosphere", version=1, as_frame=True, parser="auto")
    df = iono.frame
    y = (df["class"].astype(str) == "g").astype(int).values
    X = df.drop("class", axis=1).values.astype(np.float32)
    return X, y, None, "classification"


def get_california_housing_dataset(n_subset=2500, random_state=42):
    housing = fetch_california_housing()
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(housing.target), size=min(n_subset, len(housing.target)), replace=False)
    X = housing.data[indices].astype(np.float32)
    y = housing.target[indices].astype(np.float32)
    return X, y, None, "regression"


def get_diabetes_regression_dataset():
    diab = load_diabetes()
    return diab.data.astype(np.float32), diab.target.astype(np.float32), None, "regression"


def encode_fold_numeric(X_tr, X_te, cat_cols):
    """Fits OrdinalEncoder strictly on training fold to eliminate test-set leakage."""
    if cat_cols is None or len(cat_cols) == 0:
        return X_tr.astype(np.float32), X_te.astype(np.float32)

    n_cols = X_tr.shape[1]
    cat_set = set(cat_cols)
    out_tr = np.empty(X_tr.shape, dtype=np.float32)
    out_te = np.empty(X_te.shape, dtype=np.float32)
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    tr_cat = oe.fit_transform(np.asarray(X_tr[:, cat_cols], dtype=str))
    te_cat = oe.transform(np.asarray(X_te[:, cat_cols], dtype=str))
    for k, c in enumerate(cat_cols):
        out_tr[:, c] = tr_cat[:, k].astype(np.float32)
        out_te[:, c] = te_cat[:, k].astype(np.float32)
    for c in range(n_cols):
        if c not in cat_set:
            out_tr[:, c] = X_tr[:, c].astype(np.float32)
            out_te[:, c] = X_te[:, c].astype(np.float32)
    return out_tr, out_te


def warmup_jit():
    """Pre-compiles Numba JIT paths before fold timing."""
    Xc, yc = load_breast_cancer(return_X_y=True)
    EvoBoostClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(Xc[:60], yc[:60])
    df_cat = pd.DataFrame({"c": ["a", "b", "c", "a", "b", "c"] * 5, "x": np.arange(30, dtype=np.float32)})
    y_cat = np.array([0, 1, 0, 1, 0, 1] * 5)
    EvoBoostClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(df_cat, y_cat)
    EvoBoostRegressor(n_estimators=2, population_size=10, generations=2, max_nodes=25, random_state=42).fit(
        Xc[:60, :5].astype(np.float32), yc[:60].astype(np.float32)
    )


def run_benchmarks():
    print("=" * 80)
    print("   EVOBOOST 5-FOLD CV MULTI-DATASET BENCHMARK (MATCHED HYPERPARAMETERS)   ")
    print("=" * 80)
    warmup_jit()

    dataset_loaders = [
        ("Titanic Survival", get_titanic_dataset),
        ("Breast Cancer Diagnostic", get_breast_cancer_dataset),
        ("Banknote Authentication", get_banknote_dataset),
        ("Ionosphere Radar", get_ionosphere_dataset),
        ("Synthetic Non-Linear XOR", get_synthetic_xor_dataset),
        ("German Credit (Risk)", get_german_credit_dataset),
        ("Pima Indians Diabetes", get_pima_diabetes_dataset),
        ("California Housing", get_california_housing_dataset),
        ("Diabetes Progression (Reg)", get_diabetes_regression_dataset),
    ]

    summary_rows = []
    binary_acc_matrix = []  # shape: (n_binary_datasets, n_models)
    binary_auc_matrix = []
    binary_model_order = [
        "Baseline CART",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "EvoBoost (Ours)",
    ]

    for name, loader in dataset_loaders:
        print(f"\n---> Dataset: {name}")
        X, y, cat_cols, task = loader()
        print(f"     Samples: {X.shape[0]} | Features: {X.shape[1]} | Task: {task} | CatCols: {cat_cols}")

        splitter = (
            StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            if task == "classification"
            else KFold(n_splits=5, shuffle=True, random_state=42)
        )

        if task == "classification":
            model_names = binary_model_order
            def make_models():
                return {
                    "Baseline CART": (DecisionTreeClassifier(max_depth=5, random_state=42), "num"),
                    "XGBoost": (XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, eval_metric="logloss"), "num"),
                    "LightGBM": (LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, verbose=-1), "num"),
                    "CatBoost": (CatBoostClassifier(iterations=30, depth=4, learning_rate=0.10, random_seed=42, verbose=0), "num"),
                    "EvoBoost (Ours)": (EvoBoostClassifier(
                        n_estimators=30, learning_rate=0.10, population_size=60, generations=15,
                        max_nodes=15, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
                    ), "raw"),
                }
        else:
            model_names = binary_model_order
            def make_models():
                return {
                    "Baseline CART": (DecisionTreeRegressor(max_depth=5, random_state=42), "num"),
                    "XGBoost": (XGBRegressor(n_estimators=30, max_depth=4, learning_rate=0.15, random_state=42), "num"),
                    "LightGBM": (LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.15, random_state=42, verbose=-1), "num"),
                    "CatBoost": (CatBoostRegressor(iterations=30, depth=4, learning_rate=0.15, random_seed=42, verbose=0), "num"),
                    "EvoBoost (Ours)": (EvoBoostRegressor(
                        n_estimators=30, learning_rate=0.15, population_size=60, generations=15,
                        max_nodes=25, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
                    ), "raw"),
                }

        fold_metrics = {m: {"m1": [], "m2": [], "time": []} for m in model_names}

        for fold_idx, (tr_idx, te_idx) in enumerate(splitter.split(X, y)):
            X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            X_tr_num, X_te_num = encode_fold_numeric(X_tr_raw, X_te_raw, cat_cols)

            fold_models = make_models()
            for m_name, (model, d_type) in fold_models.items():
                X_tr_in = X_tr_raw if d_type == "raw" else X_tr_num
                X_te_in = X_te_raw if d_type == "raw" else X_te_num

                t0 = time.perf_counter()
                model.fit(X_tr_in, y_tr)
                fit_s = time.perf_counter() - t0
                preds = model.predict(X_te_in)

                if task == "classification":
                    acc = accuracy_score(y_te, preds) * 100.0
                    probs = model.predict_proba(X_te_in)[:, 1]
                    auc = roc_auc_score(y_te, probs)
                    fold_metrics[m_name]["m1"].append(acc)
                    fold_metrics[m_name]["m2"].append(auc)
                else:
                    r2 = r2_score(y_te, preds)
                    rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
                    fold_metrics[m_name]["m1"].append(r2)
                    fold_metrics[m_name]["m2"].append(rmse)
                fold_metrics[m_name]["time"].append(fit_s)

        if task == "classification":
            binary_acc_matrix.append([float(np.mean(fold_metrics[m]["m1"])) for m in model_names])
            binary_auc_matrix.append([float(np.mean(fold_metrics[m]["m2"])) for m in model_names])

        for m_name in model_names:
            m1_arr = np.array(fold_metrics[m_name]["m1"])
            m2_arr = np.array(fold_metrics[m_name]["m2"])
            t_arr = np.array(fold_metrics[m_name]["time"])
            if task == "classification":
                m1_str = f"{m1_arr.mean():.2f} ± {m1_arr.std():.2f}%"
                m2_str = f"{m2_arr.mean():.4f} ± {m2_arr.std():.4f}"
                summary_rows.append({
                    "Dataset": name, "Task": task, "Model": m_name,
                    "Accuracy (%)": m1_str, "AUC-ROC": m2_str,
                    "Time (s)": f"{t_arr.mean():.3f}",
                })
                print(f"  * {m_name:<18} | Acc: {m1_str:<16} | AUC: {m2_str:<18} | Time: {t_arr.mean():.3f}s")
            else:
                m1_str = f"{m1_arr.mean():.4f} ± {m1_arr.std():.4f}"
                m2_str = f"{m2_arr.mean():.4f} ± {m2_arr.std():.4f}"
                summary_rows.append({
                    "Dataset": name, "Task": task, "Model": m_name,
                    "R2": m1_str, "RMSE": m2_str,
                    "Time (s)": f"{t_arr.mean():.3f}",
                })
                print(f"  * {m_name:<18} | R2: {m1_str:<18} | RMSE: {m2_str:<18} | Time: {t_arr.mean():.3f}s")

    # Summary statistics across 7 binary datasets
    acc_mat = np.array(binary_acc_matrix)
    auc_mat = np.array(binary_auc_matrix)
    mean_accs = np.mean(acc_mat, axis=0)
    mean_acc_ranks = np.mean(np.array([rankdata(-row, method="average") for row in acc_mat]), axis=0)
    mean_auc_ranks = np.mean(np.array([rankdata(-row, method="average") for row in auc_mat]), axis=0)

    stat_acc, p_acc = friedmanchisquare(*[acc_mat[:, j] for j in range(acc_mat.shape[1])])
    stat_auc, p_auc = friedmanchisquare(*[auc_mat[:, j] for j in range(auc_mat.shape[1])])

    print("\n" + "=" * 80)
    print("              7-DATASET BINARY SUMMARY (5-FOLD CV MEAN)             ")
    print("=" * 80)
    for j, m_name in enumerate(binary_model_order):
        print(f"  * {m_name:<18} | Mean Acc: {mean_accs[j]:.2f}% | Rank Acc: {mean_acc_ranks[j]:.2f} | Rank AUC: {mean_auc_ranks[j]:.2f}")
    print(f"Friedman Test (Acc): chi2 = {stat_acc:.4f}, p = {p_acc:.4f}")
    print(f"Friedman Test (AUC): chi2 = {stat_auc:.4f}, p = {p_auc:.4f}")

    df_out = pd.DataFrame(summary_rows)
    out_path = os.path.join(os.path.dirname(__file__), "popular_benchmark_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost 5-Fold CV Multi-Dataset Benchmark Results\n\n")
        cols = list(df_out.columns)
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for _, row in df_out.iterrows():
            f.write("| " + " | ".join(str(v) for v in row.values) + " |\n")
        f.write("\n## Binary 7-Dataset Aggregate Summary\n\n")
        f.write("| Model | Mean Accuracy (%) | Mean Rank (Acc) | Mean Rank (AUC) |\n")
        f.write("| --- | --- | --- | --- |\n")
        for j, m_name in enumerate(binary_model_order):
            f.write(f"| {m_name} | {mean_accs[j]:.2f}% | {mean_acc_ranks[j]:.2f} | {mean_auc_ranks[j]:.2f} |\n")
        f.write(f"\nFriedman chi2 (Acc) = {stat_acc:.4f} (p = {p_acc:.4f}); chi2 (AUC) = {stat_auc:.4f} (p = {p_auc:.4f})\n")
    print(f"\nSaved benchmark results to: '{out_path}'")


if __name__ == "__main__":
    run_benchmarks()
