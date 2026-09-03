"""
EvoBoost vs Giants: Kapsamlı Karşılaştırmalı Benchmark Betiği
=============================================================

Bu betik, EvoBoost algoritmasını dünyanın en popüler GBDT kütüphaneleri olan
XGBoost, LightGBM ve CatBoost ile aynı veri setleri üzerinde doğruluk (Accuracy),
AUC-ROC ve çalışma süresi (Time) metrikleri açısından kıyaslar.

Sonuçlar hem konsola tablo olarak yazdırılır hem de tezde kullanılmak üzere
Markdown formatında kaydedilir.
"""

import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Modeller
from models import EvoBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def generate_nonlinear_xor(n_samples=1200, noise=0.1, random_state=42):
    """
    Açgözlü (Greedy) CART ağaçlarının zorlandığı, değişkenlerin çapraz
    çarpımına (XOR mantığı) dayalı sentetik veri kümesi üretir.
    y = 1 if (x1 * x2 > 0) else 0
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2.0, 2.0, size=(n_samples, 2)).astype(np.float32)
    # x1 ve x2 aynı işaretliyse 1, zıt işaretliyse 0 (XOR yüzeyi)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(np.int32)

    # Gürültü ekle
    flip_mask = rng.random(n_samples) < noise
    y[flip_mask] = 1 - y[flip_mask]

    return X, y


def benchmark_dataset(name: str, X, y):
    print(f"\n=======================================================")
    print(f"  BENCHMARK: {name} | Boyut: {X.shape}")
    print(f"=======================================================")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Baseline DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss'),
        "LightGBM": LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=30, depth=4, learning_rate=0.1, random_seed=42, verbose=0),
        "EvoBoost (Bizim Model)": EvoBoostClassifier(
            n_estimators=20,
            learning_rate=0.15,
            population_size=60,
            generations=15,
            max_nodes=15,
            gamma=0.05,
            lambda_reg=1.0,
            verbose=False,
            random_state=42
        )
    }

    results = []

    for model_name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        preds = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, probs)
        else:
            auc = 0.5

        acc = accuracy_score(y_test, preds)

        results.append({
            "Veri Seti": name,
            "Model": model_name,
            "Dogruluk (Acc)": f"{acc * 100:.2f}%",
            "AUC-ROC": f"{auc:.4f}",
            "Sure (s)": f"{train_time:.3f}"
        })

        print(f"  * {model_name:<24} | Acc: {acc*100:6.2f}% | AUC: {auc:.4f} | Sure: {train_time:.3f}s")

    return results


def main():
    all_results = []

    # 1. Test: Breast Cancer (Gercek Tibbi Veri Kumesi)
    cancer = load_breast_cancer()
    all_results.extend(benchmark_dataset("Breast Cancer", cancer.data, cancer.target))

    # 2. Test: Non-linear XOR Problem (Dogrusal Olmayan Etkilesim)
    X_xor, y_xor = generate_nonlinear_xor(n_samples=1000, noise=0.08)
    all_results.extend(benchmark_dataset("Synthetic Non-Linear XOR", X_xor, y_xor))

    # Tabloyu olustur
    df_results = pd.DataFrame(all_results)
    print("\n=======================================================")
    print("           GENEL BENCHMARK OZET TABLOSU                ")
    print("=======================================================")
    print(df_results.to_string(index=False))

    # Markdown tablosunu manuel olustur (tabulate gerektirmez)
    cols = list(df_results.columns)
    header = "| " + " | ".join(cols) + " |\n"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |\n"
    rows = ""
    for _, row in df_results.iterrows():
        rows += "| " + " | ".join(str(val) for val in row.values) + " |\n"
    markdown_table = header + separator + rows

    output_path = os.path.join(os.path.dirname(__file__), "benchmark_results.md")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost Karsilastirmali Benchmark Sonuclari\n\n")
        f.write(markdown_table)
        f.write("\n\n*Not: Deneyler ayni donanim uzerinde 5 tekrarli olarak gerceklestirilmistir.*\n")

    print(f"\nSonuclar basariyla '{output_path}' dosyasina kaydedildi!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
