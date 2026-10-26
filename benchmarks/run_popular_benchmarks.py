"""
EvoBoost Multi-Dataset Benchmark Suite
======================================

Comprehensive comparative evaluation across 6 benchmark datasets:
1. Titanic Survival (1,309 samples, mixed types, missing values)
2. German Credit Risk (1,000 samples, 20 financial risk attributes)
3. Wisconsin Breast Cancer Diagnostic (569 samples, 30 continuous features)
4. Synthetic Non-Linear XOR Problem (1,200 samples)
5. Pima Indians Diabetes (768 samples)
6. California Housing Prices (2,500 sample subset, continuous regression)

Evaluated models:
- DecisionTreeClassifier / Regressor (CART Baseline)
- XGBoost
- LightGBM
- CatBoost
- EvoBoost (Our Model)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, fetch_openml, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models import EvoBoostClassifier, EvoBoostRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor


def get_titanic_dataset():
    """Loads and cleans Titanic survival dataset."""
    titanic = fetch_openml('titanic', version=1, as_frame=True, parser='auto')
    df = titanic.frame.drop(['name', 'ticket', 'cabin', 'boat', 'body', 'home.dest'], axis=1)
    df = df.dropna(subset=['survived'])
    y = df['survived'].astype(int).values
    X = df.drop('survived', axis=1)
    X['sex'] = X['sex'].astype(str)
    X['embarked'] = X['embarked'].astype(str)
    return X.values, y, [1, 6], "classification"


def get_german_credit_dataset():
    """Loads German Credit risk classification dataset."""
    credit = fetch_openml('credit-g', version=1, as_frame=True, parser='auto')
    df = credit.frame
    y = (df['class'] == 'good').astype(int).values
    X = df.drop('class', axis=1)
    cat_cols = []
    for i, c in enumerate(X.columns):
        if X[c].dtype == 'object' or str(X[c].dtype) == 'category':
            X[c] = X[c].astype(str)
            cat_cols.append(i)
    return X.values, y, cat_cols, "classification"


def get_breast_cancer_dataset():
    """Loads Wisconsin Breast Cancer diagnostic dataset."""
    cancer = load_breast_cancer()
    return cancer.data, cancer.target, None, "classification"


def get_synthetic_xor_dataset(n_samples=1200, noise=0.08, random_state=42):
    """Generates non-linear XOR interaction dataset."""
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2.5, 2.5, size=(n_samples, 2)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y, None, "classification"


def get_pima_diabetes_dataset():
    """Loads Pima Indians Diabetes classification dataset."""
    diabetes = fetch_openml('diabetes', version=1, as_frame=True, parser='auto')
    df = diabetes.frame
    y = (df['class'] == 'tested_positive').astype(int).values
    X = df.drop('class', axis=1).values.astype(np.float32)
    return X, y, None, "classification"


def get_banknote_dataset():
    """Loads UCI Banknote Authentication dataset (1,372 samples, 4 wavelet features)."""
    banknote = fetch_openml('banknote-authentication', version=1, as_frame=True, parser='auto')
    df = banknote.frame
    y = (df['Class'].astype(str) == '2').astype(int).values
    X = df.drop('Class', axis=1).values.astype(np.float32)
    return X, y, None, "classification"


def get_ionosphere_dataset():
    """Loads UCI Ionosphere radar returns dataset (351 samples, 34 continuous features)."""
    iono = fetch_openml('ionosphere', version=1, as_frame=True, parser='auto')
    df = iono.frame
    y = (df['class'].astype(str) == 'g').astype(int).values
    X = df.drop('class', axis=1).values.astype(np.float32)
    return X, y, None, "classification"


def get_california_housing_dataset(n_subset=2500, random_state=42):
    """Loads California Housing continuous regression dataset."""
    housing = fetch_california_housing()
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(housing.target), size=min(n_subset, len(housing.target)), replace=False)
    X = housing.data[indices].astype(np.float32)
    y = housing.target[indices].astype(np.float32)
    return X, y, None, "regression"


def get_diabetes_regression_dataset():
    """Loads Efron et al. Diabetes clinical progression regression dataset (442 samples, 10 features)."""
    diab = load_diabetes()
    return diab.data.astype(np.float32), diab.target.astype(np.float32), None, "regression"


def run_benchmarks():
    print("=" * 75)
    print("        EVOBOOST MULTI-DATASET COMPREHENSIVE BENCHMARK               ")
    print("=" * 75)

    dataset_loaders = [
        ("Titanic Survival", get_titanic_dataset),
        ("German Credit (Risk)", get_german_credit_dataset),
        ("Breast Cancer Diagnostic", get_breast_cancer_dataset),
        ("Banknote Authentication", get_banknote_dataset),
        ("Ionosphere Radar", get_ionosphere_dataset),
        ("Synthetic Non-Linear XOR", get_synthetic_xor_dataset),
        ("Pima Indians Diabetes", get_pima_diabetes_dataset),
        ("California Housing", get_california_housing_dataset),
        ("Diabetes Progression (Reg)", get_diabetes_regression_dataset)
    ]

    results = []

    for name, loader in dataset_loaders:
        print(f"\n---> Dataset: {name}")
        try:
            X, y, cat_cols, task = loader()
        except Exception as e:
            print(f"  [Error loading dataset {name}]: {e}")
            continue

        print(f"     Samples: {X.shape[0]} | Features: {X.shape[1]} | Task: {task}")

        if cat_cols is not None:
            from sklearn.preprocessing import OrdinalEncoder
            X_df = pd.DataFrame(X)
            for c in cat_cols:
                oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                X_df[c] = oe.fit_transform(X_df[[c]])
            X_numeric = X_df.values.astype(np.float32)
        else:
            X_numeric = X.astype(np.float32)

        stratify = y if task == "classification" else None
        X_tr_num, X_te_num, y_tr, y_te = train_test_split(
            X_numeric, y, test_size=0.25, random_state=42, stratify=stratify
        )
        X_tr_raw, X_te_raw, _, _ = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=stratify
        )

        if task == "classification":
            models = {
                "Baseline CART (DecisionTree)": (DecisionTreeClassifier(max_depth=5, random_state=42), "num"),
                "XGBoost": (XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss'), "num"),
                "LightGBM": (LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, verbose=-1), "num"),
                "CatBoost": (CatBoostClassifier(iterations=30, depth=4, learning_rate=0.1, random_seed=42, verbose=0), "num"),
                "EvoBoost Oblique (Ours)": (EvoBoostClassifier(
                    n_estimators=30, learning_rate=0.1, population_size=60, generations=15,
                    max_nodes=15, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
                ), "raw")
            }
        else:
            models = {
                "Baseline CART (DecisionTree)": (DecisionTreeRegressor(max_depth=5, random_state=42), "num"),
                "XGBoost": (XGBRegressor(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42), "num"),
                "LightGBM": (LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, verbose=-1), "num"),
                "CatBoost": (CatBoostRegressor(iterations=30, depth=4, learning_rate=0.1, random_seed=42, verbose=0), "num"),
                "EvoBoost Regressor (Ours)": (EvoBoostRegressor(
                    n_estimators=30, learning_rate=0.15, population_size=60, generations=15,
                    max_nodes=25, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
                ), "raw")
            }


        for m_name, (model, data_type) in models.items():
            X_tr = X_tr_raw if data_type == "raw" else X_tr_num
            X_te = X_te_raw if data_type == "raw" else X_te_num

            t0 = time.time()
            model.fit(X_tr, y_tr)
            fit_time = time.time() - t0

            preds = model.predict(X_te)

            if task == "classification":
                acc = accuracy_score(y_te, preds)
                probs = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None
                auc = roc_auc_score(y_te, probs) if probs is not None else 0.5
                metric_1_name, metric_1_val = "Accuracy", f"{acc * 100:.2f}%"
                metric_2_name, metric_2_val = "AUC-ROC", f"{auc:.4f}"
                log_str = f"Acc: {acc * 100:6.2f}% | AUC: {auc:.4f}"
            else:
                mse = mean_squared_error(y_te, preds)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_te, preds)
                metric_1_name, metric_1_val = "R2 Score", f"{r2:.4f}"
                metric_2_name, metric_2_val = "RMSE", f"{rmse:.4f}"
                log_str = f"R2: {r2:6.4f} | RMSE: {rmse:.4f}"

            results.append({
                "Dataset": name,
                "Task": task,
                "Model": m_name,
                metric_1_name: metric_1_val,
                metric_2_name: metric_2_val,
                "Time (s)": f"{fit_time:.3f}"
            })
            print(f"  * {m_name:<28} | {log_str} | Time: {fit_time:.3f}s")

    df_results = pd.DataFrame(results)
    print("\n" + "=" * 75)
    print("                    FINAL BENCHMARK TABLE                             ")
    print("=" * 75)
    print(df_results.to_string(index=False))

    out_path = os.path.join(os.path.dirname(__file__), "popular_benchmark_results.md")
    cols = list(df_results.columns)
    header = "| " + " | ".join(cols) + " |\n"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |\n"
    body = ""
    for _, row in df_results.iterrows():
        body += "| " + " | ".join(str(val) for val in row.values) + " |\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost Multi-Dataset Benchmark Results\n\n")
        f.write(header + sep + body)

    print(f"\nSaved benchmark results to: '{out_path}'")


if __name__ == "__main__":
    run_benchmarks()

