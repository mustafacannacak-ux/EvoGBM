"""
EvoGBM Hyperparameter Sensitivity and Leaf-Count Studies
========================================================

1. Part A: Ordered target encoding smoothing weight alpha_k sensitivity
   (fixed alpha vs evolved bounds on Titanic Survival & German Credit Risk).
2. Part B: GA hyperparameter sensitivity (k_tour, sigma_phi/sigma_theta, p_prune)
   with mean active leaf count per tree on WDBC, Banknote, and Rotated Diagonal.
3. Part C: active leaf count on California Housing.

The Rotated Diagonal sample is uniform on [-3, 3]^2; the 30-dataset benchmark uses
normal features. The significance tests are in run_30dataset_benchmarks.py.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml, load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evogbm import EvoGBMClassifier, EvoGBMRegressor
from evogbm.core._genetics import get_tree_topology


def get_titanic():
    titanic = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df = titanic.frame.drop(["name", "ticket", "cabin", "boat", "body", "home.dest"], axis=1)
    df = df.dropna(subset=["survived"])
    y = df["survived"].astype(int).values
    X = df.drop("survived", axis=1)
    X["sex"] = X["sex"].astype(str)
    X["embarked"] = X["embarked"].astype(str)
    return X.values, y, [1, 6]


def get_german_credit():
    credit = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df = credit.frame
    y = (df["class"] == "good").astype(int).values
    X = df.drop("class", axis=1)
    cat_cols = []
    for i, c in enumerate(X.columns):
        if X[c].dtype == "object" or str(X[c].dtype) == "category":
            X[c] = X[c].astype(str)
            cat_cols.append(i)
    return X.values, y, cat_cols


def get_banknote():
    banknote = fetch_openml("banknote-authentication", version=1, as_frame=True, parser="auto")
    df = banknote.frame
    y = (df["Class"].astype(str) == "2").astype(int).values
    X = df.drop("Class", axis=1).values.astype(np.float32)
    return X, y, None


def get_rotated_diagonal(n_samples=1500, noise=0.04, random_state=42):
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-3.0, 3.0, size=(n_samples, 2)).astype(np.float32)
    y = ((X[:, 0] + 1.5 * X[:, 1]) > 0).astype(int)
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]
    return X, y, None


def count_active_leaves(tree, max_nodes):
    leaves, _ = get_tree_topology(
        tree["feature_matrix"],
        tree["left_child_matrix"],
        tree["right_child_matrix"],
        max_nodes,
    )
    return len(leaves)


def eval_5fold_classifier(X, y, cat_cols, **evogbm_kwargs):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, aucs, leaf_counts = [], [], []
    for tr_idx, te_idx in skf.split(X, y):
        clf = EvoGBMClassifier(
            n_estimators=30,
            learning_rate=0.10,
            population_size=60,
            generations=15,
            max_nodes=15,
            oblique=True,
            cat_features=cat_cols,
            random_state=42,
            verbose=False,
            **evogbm_kwargs,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict(X[te_idx])
        probs = clf.predict_proba(X[te_idx])[:, 1]
        accs.append(accuracy_score(y[te_idx], preds) * 100.0)
        aucs.append(roc_auc_score(y[te_idx], probs))
        for t in clf.trees_:
            leaf_counts.append(count_active_leaves(t, 15))
    return (
        float(np.mean(accs)), float(np.std(accs)),
        float(np.mean(aucs)), float(np.std(aucs)),
        float(np.mean(leaf_counts)),
    )


def warmup():
    Xc, yc = load_breast_cancer(return_X_y=True)
    EvoGBMClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(Xc[:60], yc[:60])
    df_cat = pd.DataFrame({"c": ["a", "b", "c"] * 10, "x": np.arange(30, dtype=np.float32)})
    y_cat = np.array([0, 1, 0] * 10)
    EvoGBMClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(df_cat, y_cat)
    EvoGBMRegressor(n_estimators=2, population_size=10, generations=2, max_nodes=25, random_state=42).fit(
        Xc[:60, :5].astype(np.float32), yc[:60].astype(np.float32)
    )


def run_all():
    warmup()
    lines = ["# EvoGBM Sensitivity Studies\n"]

    # ------------------------------------------------------------------
    # PART A: alpha_k Smoothing Range Sensitivity
    # ------------------------------------------------------------------
    print("=== PART A: alpha_k Sensitivity ===")
    X_tit, y_tit, cat_tit = get_titanic()
    X_ger, y_ger, cat_ger = get_german_credit()

    alpha_configs = [
        ("Fixed alpha = 1.0", (1.0, 1.0)),
        ("Fixed alpha = 4.0", (4.0, 4.0)),
        ("Evolved [0.1, 4.0]", (0.1, 4.0)),
        ("Evolved [0.5, 8.0] (Default)", (0.5, 8.0)),
        ("Evolved [0.5, 16.0]", (0.5, 16.0)),
        ("Evolved [1.0, 20.0]", (1.0, 20.0)),
    ]

    lines.append("## Part A: Per-Node Categorical Smoothing Parameter (alpha_k) Sensitivity\n")
    lines.append("| Configuration | Titanic Acc (%) | Titanic AUC-ROC | German Credit Acc (%) | German Credit AUC-ROC |")
    lines.append("| --- | --- | --- | --- | --- |")

    for label, bounds in alpha_configs:
        t_am, t_as, t_um, t_us, _ = eval_5fold_classifier(X_tit, y_tit, cat_tit, smoothing_bounds=bounds)
        g_am, g_as, g_um, g_us, _ = eval_5fold_classifier(X_ger, y_ger, cat_ger, smoothing_bounds=bounds)
        row = (
            f"| {label} | {t_am:.2f} ± {t_as:.2f} | {t_um:.4f} ± {t_us:.4f} | "
            f"{g_am:.2f} ± {g_as:.2f} | {g_um:.4f} ± {g_us:.4f} |"
        )
        print(" ", row)
        lines.append(row)

    # ------------------------------------------------------------------
    # PART B: GA Hyperparameter Sensitivity
    # ------------------------------------------------------------------
    print("\n=== PART B: GA Hyperparameter Sensitivity ===")
    Xc, yc = load_breast_cancer(return_X_y=True)
    Xw, yw, _ = Xc.astype(np.float32), yc, None
    Xb, yb, _ = get_banknote()
    Xr, yr, _ = get_rotated_diagonal()

    ga_configs = [
        ("Tournament k_tour = 2", {"tournament_size": 2}),
        ("Tournament k_tour = 3 (Default)", {"tournament_size": 3}),
        ("Tournament k_tour = 5", {"tournament_size": 5}),
        ("Small Steps (sigma_phi=0.05, sigma_theta=0.05)", {"angle_mutation_scale": 0.05, "threshold_mutation_scale": 0.05}),
        ("Default Steps (sigma_phi=0.15, sigma_theta=0.10)", {"angle_mutation_scale": 0.15, "threshold_mutation_scale": 0.10}),
        ("Large Steps (sigma_phi=0.30, sigma_theta=0.20)", {"angle_mutation_scale": 0.30, "threshold_mutation_scale": 0.20}),
        ("Prune Prob p_prune = 0.30", {"prune_prob": 0.30}),
        ("Prune Prob p_prune = 0.50 (Default)", {"prune_prob": 0.50}),
        ("Prune Prob p_prune = 0.70", {"prune_prob": 0.70}),
    ]

    lines.append("\n## Part B: Genetic Operator Hyperparameter Sensitivity (5-Fold CV)\n")
    lines.append("| Configuration | WDBC Acc (%) [Leaves] | Banknote Acc (%) [Leaves] | Rotated Diag Acc (%) [Leaves] | Mean Acc (%) |")
    lines.append("| --- | --- | --- | --- | --- |")

    for label, kw in ga_configs:
        w_a, w_s, _, _, w_l = eval_5fold_classifier(Xw, yw, None, **kw)
        b_a, b_s, _, _, b_l = eval_5fold_classifier(Xb, yb, None, **kw)
        r_a, r_s, _, _, r_l = eval_5fold_classifier(Xr, yr, None, **kw)
        mean_acc = (w_a + b_a + r_a) / 3.0
        row = (
            f"| {label} | {w_a:.2f} ± {w_s:.2f} [{w_l:.2f}] | "
            f"{b_a:.2f} ± {b_s:.2f} [{b_l:.2f}] | "
            f"{r_a:.2f} ± {r_s:.2f} [{r_l:.2f}] | {mean_acc:.2f} |"
        )
        print(" ", row)
        lines.append(row)

    # ------------------------------------------------------------------
    # PART C: Exact Active Leaf Count on California Housing (5-Fold CV)
    # ------------------------------------------------------------------
    print("\n=== PART C: California Housing Measured Leaf Count ===")
    housing = fetch_california_housing()
    rng = np.random.default_rng(42)
    idx = rng.choice(len(housing.target), size=2500, replace=False)
    Xh, yh = housing.data[idx].astype(np.float32), housing.target[idx].astype(np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cal_leaves = []
    for tr_idx, _ in kf.split(Xh, yh):
        reg = EvoGBMRegressor(
            n_estimators=30, learning_rate=0.15, population_size=60,
            generations=15, max_nodes=25, oblique=True, random_state=42, verbose=False
        )
        reg.fit(Xh[tr_idx], yh[tr_idx])
        for t in reg.trees_:
            cal_leaves.append(count_active_leaves(t, 25))
    lines.append("\n## Part C: California Housing Active Leaf Count\n")
    lines.append(
        f"- California Housing (`max_nodes=25`, 150 evolved trees across 5 folds): "
        f"Mean active leaves = {np.mean(cal_leaves):.2f} ± {np.std(cal_leaves):.2f} "
        f"(min = {np.min(cal_leaves)}, max = {np.max(cal_leaves)})\n"
    )
    print(f"  Cal Housing leaves: {np.mean(cal_leaves):.2f} +- {np.std(cal_leaves):.2f} (range {np.min(cal_leaves)}..{np.max(cal_leaves)})")

    out_path = os.path.join(os.path.dirname(__file__), "sensitivity_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[OK] Saved sensitivity results to: {out_path}")


if __name__ == "__main__":
    run_all()
