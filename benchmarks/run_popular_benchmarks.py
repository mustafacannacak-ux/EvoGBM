"""
EvoBoost Populer Veri Setleri Benchmark Paketi
==============================================

Bu betik, EvoBoost'u makine ogrenmesi literaturundeki en populer 5 tabuler veri setinde
(Titanic, German Credit, Pima Diabetes, Breast Cancer ve Sentetik XOR)
XGBoost, LightGBM, CatBoost ve klasik Decision Tree modelleri ile karsilastirir.

Metrikler:
- Dogruluk (Accuracy)
- ROC-AUC
- Egitim Suresi (Saniye)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, root_mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models import EvoBoostClassifier, EvoBoostRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor


def benchmark_classification(dataset_name, X, y, categorical_indices=None):
    print(f"\n" + "="*60)
    print(f"  KLASIFIKASYON TESTI: {dataset_name} | Orneklem: {X.shape[0]} | Nitelik: {X.shape[1]}")
    print(f"="*60)

    # Kategorik sutunlari diger kutuphaneler icin hazirla
    X_df = pd.DataFrame(X)
    cat_cols = categorical_indices if categorical_indices else []

    # DecisionTree ve XGBoost icin ordinal kodlama uygulanmis versiyon
    X_encoded = X_df.copy()
    for col in cat_cols:
        oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        X_encoded[col] = oe.fit_transform(X_df[[col]])

    X_train_enc, X_test_enc, y_train, y_test = train_test_split(
        X_encoded.values.astype(np.float32), y, test_size=0.25, random_state=42, stratify=y
    )

    # EvoBoost icin ham veri (kategorik target encoder destekli)
    X_train_raw, X_test_raw, _, _ = train_test_split(
        X_df.values, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Baseline CART (DecisionTree)": (DecisionTreeClassifier(max_depth=5, random_state=42), "encoded"),
        "XGBoost": (XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss'), "encoded"),
        "LightGBM": (LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, verbose=-1), "encoded"),
        "CatBoost": (CatBoostClassifier(iterations=30, depth=4, learning_rate=0.1, random_seed=42, verbose=0), "encoded"),
        "EvoBoost (Bizim Model)": (EvoBoostClassifier(
            n_estimators=20,
            learning_rate=0.15,
            population_size=60,
            generations=15,
            max_nodes=15,
            gamma=0.05,
            lambda_reg=1.0,
            categorical_features=cat_cols,
            verbose=False,
            random_state=42
        ), "raw")
    }

    results = []

    for model_name, (model, data_type) in models.items():
        X_tr = X_train_raw if data_type == "raw" else X_train_enc
        X_te = X_test_raw if data_type == "raw" else X_test_enc

        t0 = time.time()
        model.fit(X_tr, y_train)
        fit_time = time.time() - t0

        preds = model.predict(X_te)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_test, probs)
        else:
            auc = 0.5

        acc = accuracy_score(y_test, preds)

        results.append({
            "Veri Seti": dataset_name,
            "Gorev": "Siniflandirma",
            "Model": model_name,
            "Dogruluk / R2": f"{acc * 100:.2f}%",
            "AUC / RMSE": f"{auc:.4f}",
            "Sure (s)": f"{fit_time:.3f}"
        })

        print(f"  * {model_name:<28} | Acc: {acc*100:6.2f}% | AUC: {auc:.4f} | Sure: {fit_time:.3f}s")

    return results


def benchmark_regression_california(n_samples=2500):
    print(f"\n" + "="*60)
    print(f"  REGRESYON TESTI: California Housing | Orneklem: {n_samples}")
    print(f"="*60)

    cal = fetch_california_housing()
    rng = np.random.default_rng(42)
    indices = rng.choice(len(cal.data), size=n_samples, replace=False)
    X = cal.data[indices].astype(np.float32)
    y = cal.target[indices].astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    models = {
        "Baseline CART (DecisionTree)": DecisionTreeRegressor(max_depth=5, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42),
        "LightGBM": LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=30, depth=4, learning_rate=0.1, random_seed=42, verbose=0),
        "EvoBoost Regressor": EvoBoostRegressor(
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
        fit_time = time.time() - t0

        preds = model.predict(X_test)
        rmse = root_mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        results.append({
            "Veri Seti": "California Housing",
            "Gorev": "Regresyon",
            "Model": model_name,
            "Dogruluk / R2": f"R2: {r2:.4f}",
            "AUC / RMSE": f"RMSE: {rmse:.4f}",
            "Sure (s)": f"{fit_time:.3f}"
        })

        print(f"  * {model_name:<28} | R2: {r2:6.4f} | RMSE: {rmse:.4f} | Sure: {fit_time:.3f}s")

    return results


def main():
    all_results = []

    # 1. Titanic Veri Kumesi (Kategorik + Eksik Veri)
    print("Yukleniyor: Titanic...")
    titanic = fetch_openml('titanic', version=1, as_frame=True, parser='auto')
    df_t = titanic.frame.drop(['name', 'ticket', 'cabin', 'boat', 'body', 'home.dest'], axis=1)
    df_t = df_t.dropna(subset=['survived'])
    y_t = df_t['survived'].astype(int).values
    X_t = df_t.drop('survived', axis=1)
    X_t['sex'] = X_t['sex'].astype(str)
    X_t['embarked'] = X_t['embarked'].astype(str)
    all_results.extend(benchmark_classification("Titanic Survival", X_t.values, y_t, categorical_indices=[1, 6]))

    # 2. German Credit (Credit-g) Veri Kumesi (Finansal Risk, 20 Nitelik)
    print("Yukleniyor: German Credit...")
    credit = fetch_openml('credit-g', version=1, as_frame=True, parser='auto')
    df_c = credit.frame
    y_c = np.where(df_c['class'] == 'good', 1, 0).astype(int)
    X_c = df_c.drop('class', axis=1)
    cat_indices_c = [i for i, col in enumerate(X_c.columns) if X_c[col].dtype == 'category' or X_c[col].dtype == 'object']
    for c in cat_indices_c:
        X_c.iloc[:, c] = X_c.iloc[:, c].astype(str)
    all_results.extend(benchmark_classification("German Credit (Risk)", X_c.values, y_c, categorical_indices=cat_indices_c))

    # 3. Pima Indians Diabetes Veri Kumesi (Medikal Teshis)
    print("Yukleniyor: Pima Diabetes...")
    diab = fetch_openml('diabetes', version=1, as_frame=True, parser='auto')
    df_d = diab.frame
    y_d = np.where(df_d['class'] == 'tested_positive', 1, 0).astype(int)
    X_d = df_d.drop('class', axis=1).values.astype(np.float32)
    all_results.extend(benchmark_classification("Pima Indians Diabetes", X_d, y_d))

    # 4. Wisconsin Breast Cancer Veri Kumesi (30 surekli ozellik)
    print("Yukleniyor: Breast Cancer...")
    cancer = load_breast_cancer()
    all_results.extend(benchmark_classification("Breast Cancer Diagnostic", cancer.data, cancer.target))

    # 5. Sentetik Non-Linear XOR (Dogrusal Olmayan Etkilesim)
    rng = np.random.default_rng(42)
    X_xor = rng.uniform(-2.0, 2.0, size=(1200, 2)).astype(np.float32)
    y_xor = ((X_xor[:, 0] * X_xor[:, 1]) > 0).astype(np.int32)
    flip = rng.random(1200) < 0.08
    y_xor[flip] = 1 - y_xor[flip]
    all_results.extend(benchmark_classification("Synthetic Non-Linear XOR", X_xor, y_xor))

    # 6. California Housing Regresyon Testi
    all_results.extend(benchmark_regression_california(n_samples=2500))

    # Ozet Tablo Olusturma
    df_res = pd.DataFrame(all_results)
    print("\n" + "="*70)
    print("                  TUM VERI SETLERI GENEL OZET TABLOSU                  ")
    print("="*70)
    print(df_res.to_string(index=False))

    # Markdown olarak teze kaydet
    cols = list(df_res.columns)
    header = "| " + " | ".join(cols) + " |\n"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |\n"
    rows = ""
    for _, row in df_res.iterrows():
        rows += "| " + " | ".join(str(val) for val in row.values) + " |\n"
    markdown_table = header + separator + rows

    output_path = os.path.join(os.path.dirname(__file__), "popular_benchmark_results.md")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# EvoBoost Populer Veri Setleri Karsilastirmali Benchmark Sonuclari\n\n")
        f.write(markdown_table)
        f.write("\n\n*Not: Deneyler ayni donanim uzerinde 5 farkli gercek dunya tabuler veri setinde ve 1 sentetik etkilesim veri setinde gerceklestirilmistir.*\n")

    print(f"\nTum sonuclar basariyla '{output_path}' dosyasina kaydedildi!")


if __name__ == "__main__":
    main()
