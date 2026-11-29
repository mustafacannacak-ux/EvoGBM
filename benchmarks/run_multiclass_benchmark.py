"""
EvoBoost Multi-Class 5-Fold Cross-Validation Benchmark Suite
============================================================

Evaluates Softmax Multi-Class EvoBoost against CART, XGBoost, LightGBM,
and CatBoost using 5-fold stratified CV with matched hyperparameters
(M=30, learning_rate=0.10, population=60, generations=15, max_nodes=15).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from models import EvoBoostClassifier
from xgboost import XGBClassifier


def warmup_jit():
    Xi, yi = load_iris(return_X_y=True)
    EvoBoostClassifier(n_estimators=2, population_size=10, generations=2, max_nodes=15, random_state=42).fit(Xi, yi)


def run_multiclass_benchmarks():
    print("=" * 80)
    print("    EVOBOOST 5-FOLD CV MULTI-CLASS BENCHMARK (MATCHED HYPERPARAMETERS)   ")
    print("=" * 80)
    warmup_jit()

    datasets = [
        ("Iris (3 Classes)", load_iris),
        ("Wine Recognition (3 Classes)", load_wine),
        ("Optical Digits (10 Classes)", load_digits),
    ]

    model_order = [
        "Baseline CART",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "EvoBoost (Ours)",
    ]
    rows = []
    mean_acc_by_model = {m: [] for m in model_order}

    for name, loader in datasets:
        data = loader()
        X, y = data.data.astype(np.float32), data.target
        n_classes = len(np.unique(y))
        print(f"\n---> Dataset: {name} | Samples: {X.shape[0]} | Features: {X.shape[1]} | Classes: {n_classes}")

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_stats = {m: {"acc": [], "f1": [], "time": []} for m in model_order}

        for tr_idx, te_idx in skf.split(X, y):
            X_tr, X_te = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]

            models = {
                "Baseline CART": DecisionTreeClassifier(max_depth=5, random_state=42),
                "XGBoost": XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, eval_metric="mlogloss"),
                "LightGBM": LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, verbose=-1),
                "CatBoost": CatBoostClassifier(iterations=30, depth=4, learning_rate=0.10, random_seed=42, verbose=0),
                "EvoBoost (Ours)": EvoBoostClassifier(
                    n_estimators=30, learning_rate=0.10, population_size=60, generations=15,
                    max_nodes=15, oblique=True, random_state=42, verbose=False
                ),
            }

            for m_name, model in models.items():
                t0 = time.perf_counter()
                model.fit(X_tr, y_tr)
                fit_s = time.perf_counter() - t0
                preds = model.predict(X_te)
                fold_stats[m_name]["acc"].append(accuracy_score(y_te, preds) * 100.0)
                fold_stats[m_name]["f1"].append(f1_score(y_te, preds, average="macro"))
                fold_stats[m_name]["time"].append(fit_s)

        for m_name in model_order:
            acc_a = np.array(fold_stats[m_name]["acc"])
            f1_a = np.array(fold_stats[m_name]["f1"])
            t_a = np.array(fold_stats[m_name]["time"])
            mean_acc_by_model[m_name].append(float(acc_a.mean()))
            acc_s = f"{acc_a.mean():.2f} ± {acc_a.std():.2f}%"
            f1_s = f"{f1_a.mean():.4f} ± {f1_a.std():.4f}"
            rows.append({
                "Dataset": name,
                "Classes": n_classes,
                "Model": m_name,
                "Accuracy (%)": acc_s,
                "F1-Macro": f1_s,
                "Time (s)": f"{t_a.mean():.3f}",
            })
            print(f"  * {m_name:<18} | Acc: {acc_s:<16} | F1-Macro: {f1_s:<18} | Time: {t_a.mean():.3f}s")

    print("\n" + "=" * 80)
    print("               3-DATASET MULTI-CLASS MEAN ACCURACY                   ")
    print("=" * 80)
    for m_name in model_order:
        print(f"  * {m_name:<18} | Mean Acc: {np.mean(mean_acc_by_model[m_name]):.2f}%")

    df_res = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), "multiclass_benchmark_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost 5-Fold CV Multi-Class Benchmark Results\n\n")
        cols = list(df_res.columns)
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for _, row in df_res.iterrows():
            f.write("| " + " | ".join(str(v) for v in row.values) + " |\n")
        f.write("\n## Aggregate Mean Accuracy\n\n")
        for m_name in model_order:
            f.write(f"- {m_name}: {np.mean(mean_acc_by_model[m_name]):.2f}%\n")
    print(f"\nSaved multi-class benchmark results to: '{out_path}'")


if __name__ == "__main__":
    run_multiclass_benchmarks()
