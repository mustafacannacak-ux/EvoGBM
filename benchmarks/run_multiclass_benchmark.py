"""
EvoBoost Multi-Class Classification Benchmark Suite
===================================================

Compares EvoBoost's Softmax Multi-Class Boosting against:
1. CART (DecisionTreeClassifier)
2. XGBoost (multi:softprob)
3. LightGBM (multiclass)
4. CatBoost (MultiClass)

Datasets:
- Iris Dataset (3 classes, 4 features)
- Wine Recognition Dataset (3 classes, 13 features)
- Optical Recognition of Handwritten Digits (10 classes, 64 features, 1,797 samples)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models import EvoBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def run_multiclass_benchmarks():
    print("=" * 75)
    print("      EVOBOOST MULTI-CLASS CLASSIFICATION BENCHMARK SUITE          ")
    print("=" * 75)

    datasets = [
        ("Iris (3 Classes)", load_iris),
        ("Wine Recognition (3 Classes)", load_wine),
        ("Optical Digits (10 Classes)", load_digits)
    ]

    all_results = []

    for name, loader in datasets:
        data = loader()
        X, y = data.data.astype(np.float32), data.target
        n_classes = len(np.unique(y))
        print(f"\n---> Dataset: {name} | Samples: {X.shape[0]} | Features: {X.shape[1]} | Classes: {n_classes}")

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        models = {
            "Baseline CART (DecisionTree)": DecisionTreeClassifier(max_depth=5, random_state=42),
            "XGBoost": XGBClassifier(n_estimators=20, max_depth=4, learning_rate=0.15, random_state=42, eval_metric='mlogloss'),
            "LightGBM": LGBMClassifier(n_estimators=20, max_depth=4, learning_rate=0.15, random_state=42, verbose=-1),
            "CatBoost": CatBoostClassifier(iterations=20, depth=4, learning_rate=0.15, random_seed=42, verbose=0),
            "EvoBoost Multi-Class (Ours)": EvoBoostClassifier(
                n_estimators=20, learning_rate=0.15, population_size=50, generations=12,
                max_nodes=20, oblique=True, random_state=42, verbose=False
            )
        }

        for m_name, model in models.items():
            t0 = time.time()
            model.fit(X_tr, y_tr)
            fit_time = time.time() - t0

            preds = model.predict(X_te)
            acc = accuracy_score(y_te, preds)
            f1 = f1_score(y_te, preds, average='macro')

            all_results.append({
                "Dataset": name,
                "Classes": n_classes,
                "Model": m_name,
                "Accuracy": f"{acc * 100:.2f}%",
                "F1-Macro": f"{f1:.4f}",
                "Time (s)": f"{fit_time:.3f}"
            })
            print(f"  * {m_name:<28} | Acc: {acc * 100:6.2f}% | F1-Macro: {f1:.4f} | Time: {fit_time:.3f}s")

    df_res = pd.DataFrame(all_results)
    print("\n" + "=" * 75)
    print("                    FINAL MULTI-CLASS TABLE                           ")
    print("=" * 75)
    print(df_res.to_string(index=False))

    out_path = os.path.join(os.path.dirname(__file__), "multiclass_benchmark_results.md")
    cols = list(df_res.columns)
    header = "| " + " | ".join(cols) + " |\n"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |\n"
    body = ""
    for _, row in df_res.iterrows():
        body += "| " + " | ".join(str(val) for val in row.values) + " |\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost Multi-Class Classification Benchmark Results\n\n")
        f.write(header + sep + body)

    print(f"\nSaved multi-class benchmark results to: '{out_path}'")


if __name__ == "__main__":
    from sklearn.tree import DecisionTreeClassifier
    run_multiclass_benchmarks()
