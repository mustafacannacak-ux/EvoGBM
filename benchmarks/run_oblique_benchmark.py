"""
Evo-Oblique Boost: Benchmark Experiment Against GBDT Libraries
==============================================================

Evaluates the performance of EvoBoost with oblique linear combination splits
(w1*x1 + w2*x2 >= theta) against standard axis-aligned XGBoost, LightGBM,
CART Decision Trees, and Standard EvoBoost.

Scenarios:
1. Rotated Diagonal Hyperplane: Ground truth boundary is a tilted linear hyperplane (x1 + 1.5*x2 > 0)
2. Wisconsin Breast Cancer Diagnostic Dataset (30 continuous attributes)
3. Titanic Survival Dataset (Mixed categorical, numerical, and missing data)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models import EvoBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def generate_rotated_hyperplane(n_samples=1500, noise=0.04, random_state=42):
    """
    Generates synthetic dataset where the true separating boundary is tilted:
    1.0 * x0 + 1.5 * x1 > 0.
    Axis-aligned models are forced to construct staircase approximations,
    whereas an oblique tree solves it with a single cut.
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-3.0, 3.0, size=(n_samples, 2)).astype(np.float32)
    linear_comb = 1.0 * X[:, 0] + 1.5 * X[:, 1]
    y = (linear_comb > 0).astype(np.int32)

    # Inject 4% label noise
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y


def run_oblique_experiment():
    print("\n" + "="*70)
    print("      EVO-OBLIQUE BOOST VS GBDT BENCHMARK EXPERIMENT          ")
    print("="*70)

    datasets = {}

    # 1. Rotated Diagonal Hyperplane
    X_diag, y_diag = generate_rotated_hyperplane(n_samples=1500, noise=0.04)
    datasets["1. Rotated Diagonal (x1 + 1.5*x2 > 0)"] = (X_diag, y_diag, None)

    # 2. Breast Cancer
    cancer = load_breast_cancer()
    datasets["2. Breast Cancer (30 Features)"] = (cancer.data, cancer.target, None)

    # 3. Titanic Survival
    titanic = fetch_openml('titanic', version=1, as_frame=True, parser='auto')
    df_t = titanic.frame.drop(['name', 'ticket', 'cabin', 'boat', 'body', 'home.dest'], axis=1).dropna(subset=['survived'])
    y_t = df_t['survived'].astype(int).values
    X_t = df_t.drop('survived', axis=1)
    X_t['sex'] = X_t['sex'].astype(str)
    X_t['embarked'] = X_t['embarked'].astype(str)
    datasets["3. Titanic Survival"] = (X_t.values, y_t, [1, 6])

    all_results = []

    for d_name, (X, y, cat_cols) in datasets.items():
        print(f"\n---> Dataset: {d_name} | Shape: {X.shape}")

        if cat_cols is not None:
            # Ordinal encode for XGBoost/LightGBM
            from sklearn.preprocessing import OrdinalEncoder
            X_df = pd.DataFrame(X)
            for c in cat_cols:
                oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                X_df[c] = oe.fit_transform(X_df[[c]])
            X_num = X_df.values.astype(np.float32)
        else:
            X_num = X.astype(np.float32)

        X_tr_num, X_te_num, y_tr, y_te = train_test_split(X_num, y, test_size=0.25, random_state=42, stratify=y)
        X_tr_raw, X_te_raw, _, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        models = {
            "Baseline CART (DecisionTree)": (DecisionTreeClassifier(max_depth=5, random_state=42), "num"),
            "XGBoost (Axis-Aligned)": (XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss'), "num"),
            "LightGBM (Axis-Aligned)": (LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, verbose=-1), "num"),
            "EvoBoost (Standard Axis-Aligned)": (EvoBoostClassifier(
                n_estimators=20, learning_rate=0.15, population_size=60, generations=15,
                max_nodes=15, oblique=False, cat_features=cat_cols, random_state=42, verbose=False
            ), "raw"),
            "EvoBoost OBLIQUE (Tilted Split)": (EvoBoostClassifier(
                n_estimators=20, learning_rate=0.15, population_size=60, generations=15,
                max_nodes=15, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
            ), "raw")
        }

        for m_name, (model, d_type) in models.items():
            X_tr = X_tr_raw if d_type == "raw" else X_tr_num
            X_te = X_te_raw if d_type == "raw" else X_te_num

            t0 = time.time()
            model.fit(X_tr, y_tr)
            fit_time = time.time() - t0

            preds = model.predict(X_te)
            acc = accuracy_score(y_te, preds)
            probs = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None
            auc = roc_auc_score(y_te, probs) if probs is not None else 0.5

            all_results.append({
                "Dataset": d_name,
                "Model": m_name,
                "Accuracy": f"{acc * 100:.2f}%",
                "AUC-ROC": f"{auc:.4f}",
                "Time (s)": f"{fit_time:.3f}"
            })
            print(f"  * {m_name:<34} | Acc: {acc*100:6.2f}% | AUC: {auc:.4f} | Time: {fit_time:.3f}s")

    df_res = pd.DataFrame(all_results)
    print("\n" + "="*70)
    print("                    OBLIQUE BENCHMARK SUMMARY TABLE            ")
    print("="*70)
    print(df_res.to_string(index=False))

    out_path = os.path.join(os.path.dirname(__file__), "oblique_benchmark_results.md")
    cols = list(df_res.columns)
    header = "| " + " | ".join(cols) + " |\n"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |\n"
    body = ""
    for _, row in df_res.iterrows():
        body += "| " + " | ".join(str(val) for val in row.values) + " |\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost Oblique vs Axis-Aligned GBDT Benchmark Results\n\n")
        f.write(header + sep + body)
    print(f"\nResults successfully saved to: '{out_path}'")


if __name__ == "__main__":
    run_oblique_experiment()
