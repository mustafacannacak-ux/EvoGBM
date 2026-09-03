"""
Evo-Oblique Boost: Eğik Karar Ağaçları Kıyaslama Deneyi
======================================================

Bu deney, düğümlerde doğrusal kombinasyon (w1*x1 + w2*x2 >= theta) kullanan
EvoBoost Oblique mimarisinin, standart eksene paralel (Axis-Aligned) XGBoost,
LightGBM ve Standart EvoBoost'a karşı üstünlüğünü ortaya koyar.

Test Senaryoları:
1. Rotated Diagonal Hyperplane: Gerçek kuralın çapraz bir doğru olduğu veri (x1 + 1.5*x2 > 0)
2. Titanic ve Breast Cancer Gerçek Veri Kümeleri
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


def generate_rotated_hyperplane(n_samples=1500, noise=0.05, random_state=42):
    """
    Gerçek sınırın w1*x1 + w2*x2 = 0 olduğu çapraz veri kümesi.
    Standart ağaçlar merdiven basamağı çizmek zorunda kalırken,
    Oblique ağaç tek bir eğik doğruyla çözer!
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-3.0, 3.0, size=(n_samples, 2)).astype(np.float32)
    # Çapraz doğru: 1.0 * x0 + 1.5 * x1 > 0
    linear_comb = 1.0 * X[:, 0] + 1.5 * X[:, 1]
    y = (linear_comb > 0).astype(np.int32)

    # %5 etiket gürültüsü
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y


def run_oblique_experiment():
    print("\n" + "="*70)
    print("      EVO-OBLIQUE BOOST VS STANDART GBDT KIYASLAMA DENEYI      ")
    print("="*70)

    datasets = {}

    # 1. Çapraz Ayrım Verisi (Diagonal Hyperplane)
    X_diag, y_diag = generate_rotated_hyperplane(n_samples=1500, noise=0.04)
    datasets["1. Rotated Diagonal (x1 + 1.5*x2 > 0)"] = (X_diag, y_diag, None)

    # 2. Breast Cancer
    cancer = load_breast_cancer()
    datasets["2. Breast Cancer (30 Nitelik)"] = (cancer.data, cancer.target, None)

    # 3. Titanic
    titanic = fetch_openml('titanic', version=1, as_frame=True, parser='auto')
    df_t = titanic.frame.drop(['name', 'ticket', 'cabin', 'boat', 'body', 'home.dest'], axis=1).dropna(subset=['survived'])
    y_t = df_t['survived'].astype(int).values
    X_t = df_t.drop('survived', axis=1)
    X_t['sex'] = X_t['sex'].astype(str)
    X_t['embarked'] = X_t['embarked'].astype(str)
    datasets["3. Titanic Survival"] = (X_t.values, y_t, [1, 6])

    all_results = []

    for d_name, (X, y, cat_cols) in datasets.items():
        print(f"\n---> Veri Kümesi: {d_name} | Boyut: {X.shape}")

        if cat_cols is not None:
            # Kategorik veriyi XGBoost icin sayisala cevir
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
            "EvoBoost (Standart Axis-Aligned)": (EvoBoostClassifier(
                n_estimators=20, learning_rate=0.15, population_size=60, generations=15,
                max_nodes=15, oblique=False, categorical_features=cat_cols, random_state=42, verbose=False
            ), "raw"),
            "EvoBoost OBLIQUE (Eğik Ağaç)": (EvoBoostClassifier(
                n_estimators=20, learning_rate=0.15, population_size=60, generations=15,
                max_nodes=15, oblique=True, categorical_features=cat_cols, random_state=42, verbose=False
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
                "Veri Seti": d_name,
                "Model": m_name,
                "Dogruluk (Acc)": f"{acc * 100:.2f}%",
                "AUC-ROC": f"{auc:.4f}",
                "Sure (s)": f"{fit_time:.3f}"
            })
            print(f"  * {m_name:<34} | Acc: {acc*100:6.2f}% | AUC: {auc:.4f} | Sure: {fit_time:.3f}s")

    df_res = pd.DataFrame(all_results)
    print("\n" + "="*70)
    print("                    OBLIQUE KIYASLAMA TABLOSU                  ")
    print("="*70)
    print(df_res.to_string(index=False))

    cols = list(df_res.columns)
    header = "| " + " | ".join(cols) + " |\n"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |\n"
    rows = ""
    for _, row in df_res.iterrows():
        rows += "| " + " | ".join(str(val) for val in row.values) + " |\n"
    markdown_table = header + separator + rows

    out_path = os.path.join(os.path.dirname(__file__), "oblique_benchmark_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost Oblique (Egik) Karar Agaclari Karsilastirma Sonuclari\n\n")
        f.write(markdown_table)

    print(f"\nSonuclar basariyla '{out_path}' dosyasina kaydedildi!")


if __name__ == "__main__":
    run_oblique_experiment()
