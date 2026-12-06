"""
GenBoost Hyperparameter Sensitivity, Leaf-Count & Post-Hoc Statistical Tests
============================================================================

1. Part A: Ordered target encoding smoothing weight alpha_k sensitivity
   (fixed alpha vs evolved bounds on Titanic Survival & German Credit Risk).
2. Part B: GA hyperparameter sensitivity (k_tour, sigma_phi/sigma_theta, p_prune)
   with mean active leaf count per tree on WDBC, Banknote, and Rotated Diagonal.
3. Part C: Post-hoc Nemenyi Critical Difference & Holm-Bonferroni corrected
   pairwise Wilcoxon signed-rank tests on the 7 binary datasets' 5-fold CV
   benchmark table, plus exact active leaf count measurement on California Housing.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.datasets import fetch_california_housing, fetch_openml, load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from genboost import GenBoostClassifier, GenBoostRegressor
from genboost.core._genetics import get_tree_topology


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


def eval_5fold_classifier(X, y, cat_cols, **evo_kwargs):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, aucs, leaf_counts = [], [], []
    for tr_idx, te_idx in skf.split(X, y):
        clf = GenBoostClassifier(
            n_estimators=30,
            learning_rate=0.10,
            population_size=60,
            generations=15,
            max_nodes=15,
            oblique=True,
            cat_features=cat_cols,
            random_state=42,
            verbose=False,
            **evo_kwargs,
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
    GenBoostClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(Xc[:60], yc[:60])
    df_cat = pd.DataFrame({"c": ["a", "b", "c"] * 10, "x": np.arange(30, dtype=np.float32)})
    y_cat = np.array([0, 1, 0] * 10)
    GenBoostClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(df_cat, y_cat)
    GenBoostRegressor(n_estimators=2, population_size=10, generations=2, max_nodes=25, random_state=42).fit(
        Xc[:60, :5].astype(np.float32), yc[:60].astype(np.float32)
    )


def holm_bonferroni(pvals):
    """Returns Holm-Bonferroni adjusted p-values in original order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        val = pvals[orig_idx] * (m - rank_idx)
        running_max = max(running_max, val)
        adj[orig_idx] = min(1.0, running_max)
    return adj


def run_all():
    warmup()
    lines = ["# GenBoost Sensitivity Studies & Post-Hoc Statistical Analysis\n"]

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
    # PART C1: Exact Active Leaf Count on California Housing (5-Fold CV)
    # ------------------------------------------------------------------
    print("\n=== PART C1: California Housing Measured Leaf Count ===")
    housing = fetch_california_housing()
    rng = np.random.default_rng(42)
    idx = rng.choice(len(housing.target), size=2500, replace=False)
    Xh, yh = housing.data[idx].astype(np.float32), housing.target[idx].astype(np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cal_leaves = []
    for tr_idx, _ in kf.split(Xh, yh):
        reg = GenBoostRegressor(
            n_estimators=30, learning_rate=0.15, population_size=60,
            generations=15, max_nodes=25, oblique=True, random_state=42, verbose=False
        )
        reg.fit(Xh[tr_idx], yh[tr_idx])
        for t in reg.trees_:
            cal_leaves.append(count_active_leaves(t, 25))
    lines.append("\n## Part C: California Housing Active Leaf Count & Binary Post-Hoc Tests\n")
    lines.append(
        f"- California Housing (`max_nodes=25`, 150 evolved trees across 5 folds): "
        f"Mean active leaves = {np.mean(cal_leaves):.2f} ± {np.std(cal_leaves):.2f} "
        f"(min = {np.min(cal_leaves)}, max = {np.max(cal_leaves)})\n"
    )
    print(f"  Cal Housing leaves: {np.mean(cal_leaves):.2f} +- {np.std(cal_leaves):.2f} (range {np.min(cal_leaves)}..{np.max(cal_leaves)})")

    # ------------------------------------------------------------------
    # PART C2: Post-Hoc Nemenyi CD & Holm-Bonferroni Wilcoxon Tests (N=7)
    # ------------------------------------------------------------------
    models = ["CART", "XGBoost", "LightGBM", "CatBoost", "GenBoost"]
    # Exact 7-dataset 5-fold CV means from Table 3 / popular_benchmark_results.md
    acc_mat = np.array([
        [79.22, 80.98, 80.37, 79.15, 80.29],  # Titanic
        [92.80, 95.26, 95.61, 95.78, 96.14],  # WDBC
        [97.08, 98.54, 99.05, 97.45, 99.56],  # Banknote
        [89.74, 92.87, 94.02, 93.45, 93.16],  # Ionosphere
        [82.92, 90.92, 90.75, 91.33, 91.33],  # Synthetic XOR
        [71.50, 75.50, 74.90, 74.70, 73.90],  # German Credit
        [73.16, 76.29, 77.08, 76.82, 76.95],  # Pima
    ])
    auc_mat = np.array([
        [0.8251, 0.8606, 0.8567, 0.8397, 0.8583],
        [0.9068, 0.9888, 0.9908, 0.9919, 0.9946],
        [0.9882, 0.9995, 0.9996, 0.9981, 1.0000],
        [0.8926, 0.9598, 0.9629, 0.9688, 0.9698],
        [0.8378, 0.9178, 0.9252, 0.9257, 0.9233],
        [0.7045, 0.7766, 0.7730, 0.7685, 0.7688],
        [0.7574, 0.8232, 0.8248, 0.8270, 0.8348],
    ])

    N, k = acc_mat.shape
    q_005_k5 = 2.728  # Demsar (2006) Table 5 critical value for k=5, alpha=0.05
    cd = q_005_k5 * np.sqrt(k * (k + 1) / (6.0 * N))

    lines.append(f"- Nemenyi Critical Difference ($k={k}, N={N}, \\alpha=0.05, q_{{0.05}}={q_005_k5}$): **CD = {cd:.4f}**\n")
    for metric_name, mat in [("Accuracy", acc_mat), ("AUC-ROC", auc_mat)]:
        chi2, p_fr = friedmanchisquare(*[mat[:, j] for j in range(k)])
        ranks = np.mean([rankdata(-row, method="average") for row in mat], axis=0)
        lines.append(f"### Post-Hoc Analysis for {metric_name} (Friedman chi2={chi2:.4f}, p={p_fr:.4f})")
        lines.append("Mean Ranks: " + ", ".join(f"{m}={r:.2f}" for m, r in zip(models, ranks)))

        # Pairwise vs GenBoost (index 4)
        raw_ps, pairs = [], []
        for j in range(k - 1):
            rank_diff = ranks[j] - ranks[4]
            stat, p_w = wilcoxon(mat[:, 4], mat[:, j], zero_method="wilcox")
            raw_ps.append(float(p_w))
            pairs.append((models[j], rank_diff, stat, float(p_w)))
        adj_ps = holm_bonferroni(raw_ps)
        lines.append("| Comparison (GenBoost vs.) | Rank Diff | Nemenyi Sig (|diff| > CD) | Wilcoxon W | Raw p | Holm-Bonferroni p |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for (mname, rdiff, wstat, rp), ap in zip(pairs, adj_ps):
            n_sig = "Yes" if abs(rdiff) > cd else "No"
            row = f"| {mname} | {rdiff:+.2f} | {n_sig} | {wstat:.1f} | {rp:.4f} | {ap:.4f} |"
            lines.append(row)
            print(f"  [{metric_name}] {row}")

    out_path = os.path.join(os.path.dirname(__file__), "sensitivity_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[OK] Saved sensitivity results to: {out_path}")


if __name__ == "__main__":
    run_all()
