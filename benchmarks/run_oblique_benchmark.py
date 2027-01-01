"""
EvoGBM Oblique vs. Axis-Aligned 5-Fold CV Ablation Study
==========================================================

Isolates evolutionary topology induction (oblique=False) from bivariate oblique
hyperplane evolution (oblique=True) under matched hyperparameters (M=30, lr=0.10,
population=60, generations=15, max_nodes=15) and leak-free 5-fold stratified CV.

This is a robustness check of the ablation in run_30dataset_benchmarks.py: the
features of Rotated Diagonal are uniform on [-3, 3]^2 here and normal there, and
the baselines encode the categorical columns of Titanic differently.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from benchmarks._warmup import warm_up_models
from evogbm import EvoGBMClassifier


def generate_rotated_hyperplane(n_samples=1500, noise=0.04, random_state=42):
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-3.0, 3.0, size=(n_samples, 2)).astype(np.float32)
    y = ((1.0 * X[:, 0] + 1.5 * X[:, 1]) > 0).astype(np.int32)
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y


def encode_fold_numeric(X_tr, X_te, cat_cols):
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


def run_oblique_experiment():
    print("\n" + "=" * 80)
    print("      EVOGBM 5-FOLD CV ABLATION STUDY (OBLIQUE=FALSE VS OBLIQUE=TRUE)     ")
    print("=" * 80)
    warm_up_models()

    X_diag, y_diag = generate_rotated_hyperplane(n_samples=1500, noise=0.04)
    cancer = load_breast_cancer()
    titanic = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df_t = titanic.frame.drop(["name", "ticket", "cabin", "boat", "body", "home.dest"], axis=1).dropna(subset=["survived"])
    y_t = df_t["survived"].astype(int).values
    X_t = df_t.drop("survived", axis=1)
    X_t["sex"] = X_t["sex"].astype(str)
    X_t["embarked"] = X_t["embarked"].astype(str)

    datasets = {
        "Rotated Diagonal (x1 + 1.5*x2 > 0)": (X_diag, y_diag, None),
        "Breast Cancer (WDBC, d=30)": (cancer.data.astype(np.float32), cancer.target, None),
        "Titanic Survival (d=7, Mixed)": (X_t.values, y_t, [1, 6]),
    }

    model_order = [
        "Baseline CART",
        "XGBoost (Axis-Aligned)",
        "LightGBM (Axis-Aligned)",
        "EvoGBM (Ablated, oblique=False)",
        "EvoGBM (Full, oblique=True)",
    ]
    rows = []
    paired_ax_accs = []
    paired_obl_accs = []

    for d_name, (X, y, cat_cols) in datasets.items():
        print(f"\n---> Dataset: {d_name} | Shape: {X.shape}")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_stats = {m: {"acc": [], "auc": [], "time": []} for m in model_order}

        for tr_idx, te_idx in skf.split(X, y):
            X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            X_tr_num, X_te_num = encode_fold_numeric(X_tr_raw, X_te_raw, cat_cols)

            models = {
                "Baseline CART": (DecisionTreeClassifier(max_depth=5, random_state=42), "num"),
                "XGBoost (Axis-Aligned)": (XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, eval_metric="logloss"), "num"),
                "LightGBM (Axis-Aligned)": (LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, verbose=-1), "num"),
                "EvoGBM (Ablated, oblique=False)": (EvoGBMClassifier(
                    n_estimators=30, learning_rate=0.10, population_size=60, generations=15,
                    max_nodes=15, oblique=False, cat_features=cat_cols, random_state=42, verbose=False
                ), "raw"),
                "EvoGBM (Full, oblique=True)": (EvoGBMClassifier(
                    n_estimators=30, learning_rate=0.10, population_size=60, generations=15,
                    max_nodes=15, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
                ), "raw"),
            }

            for m_name, (model, d_type) in models.items():
                X_tr_in = X_tr_raw if d_type == "raw" else X_tr_num
                X_te_in = X_te_raw if d_type == "raw" else X_te_num
                t0 = time.perf_counter()
                model.fit(X_tr_in, y_tr)
                fit_s = time.perf_counter() - t0
                preds = model.predict(X_te_in)
                probs = model.predict_proba(X_te_in)[:, 1]
                fold_stats[m_name]["acc"].append(accuracy_score(y_te, preds) * 100.0)
                fold_stats[m_name]["auc"].append(roc_auc_score(y_te, probs))
                fold_stats[m_name]["time"].append(fit_s)

        paired_ax_accs.extend(fold_stats["EvoGBM (Ablated, oblique=False)"]["acc"])
        paired_obl_accs.extend(fold_stats["EvoGBM (Full, oblique=True)"]["acc"])

        for m_name in model_order:
            acc_a = np.array(fold_stats[m_name]["acc"])
            auc_a = np.array(fold_stats[m_name]["auc"])
            t_a = np.array(fold_stats[m_name]["time"])
            acc_s = f"{acc_a.mean():.2f} ± {acc_a.std():.2f}%"
            auc_s = f"{auc_a.mean():.4f} ± {auc_a.std():.4f}"
            rows.append({
                "Dataset": d_name,
                "Model": m_name,
                "Accuracy (%)": acc_s,
                "AUC-ROC": auc_s,
                "Time (s)": f"{t_a.mean():.3f}",
            })
            print(f"  * {m_name:<35} | Acc: {acc_s:<16} | AUC: {auc_s:<18} | Time: {t_a.mean():.3f}s")

    diff = np.array(paired_obl_accs) - np.array(paired_ax_accs)
    stat_w, p_w = wilcoxon(paired_obl_accs, paired_ax_accs, alternative="greater")
    print(f"\nAblation Wilcoxon Test (15 fold pairs, Oblique > Axis): delta = {diff.mean():+.2f}%, W = {stat_w:.2f}, p = {p_w:.4f}")

    df_res = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), "oblique_benchmark_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EvoGBM 5-Fold CV Ablation Study Results\n\n")
        f.write("This is a second sample of the ablation in `results_30datasets.md`. The features of "
                "Rotated Diagonal are uniform on [-3, 3]^2 here and normal there, and the baselines "
                "encode the categorical columns of Titanic differently.\n\n")
        cols = list(df_res.columns)
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for _, row in df_res.iterrows():
            f.write("| " + " | ".join(str(v) for v in row.values) + " |\n")
        f.write(f"\nWilcoxon signed-rank test (15 fold pairs, Oblique > Axis-Aligned): mean delta = {diff.mean():+.2f}%, W = {stat_w:.2f}, p = {p_w:.4f}\n")
    print(f"Results successfully saved to: '{out_path}'")


if __name__ == "__main__":
    run_oblique_experiment()
