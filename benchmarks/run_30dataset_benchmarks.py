"""
Full 30-Dataset Fixed-Budget 5-Fold Cross-Validation Benchmark for GenBoost
===========================================================================

Runs identical 5-fold CV (StratifiedKFold / KFold, random_state=42) across:
  - 15 Binary Classification datasets (Accuracy %, AUC-ROC, train time s)
  - 1 Geometric Ablation dataset (Rotated Diagonal) + WDBC & Titanic ablation
  - 7 Multi-Class Classification datasets (Accuracy %, Macro-F1, train time s)
  - 7 Continuous Regression datasets (R^2, RMSE, train time s + California leaf stats)

Computes Friedman chi2/p, Mean Ranks, Nemenyi Critical Difference (q_0.05 = 2.728),
and two-sided Holm-Bonferroni corrected pairwise Wilcoxon signed-rank tests.
Saves JSON and Markdown summaries to `benchmarks/results_30datasets.{json,md}`.
"""

import json
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.datasets_30 import load_all_datasets, prepare_baseline_matrices
from genboost import GenBoostClassifier, GenBoostRegressor
from genboost.core._genetics import get_tree_topology


def warmup_jit():
    Xc, yc = load_breast_cancer(return_X_y=True)
    GenBoostClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(Xc[:60], yc[:60])
    GenBoostRegressor(n_estimators=2, population_size=10, generations=2, max_nodes=25, random_state=42).fit(Xc[:60], yc[:60].astype(np.float32))
    df_cat = pd.DataFrame({"c": ["a", "b", "c"] * 20, "x": np.linspace(-1, 1, 60, dtype=np.float32)})
    GenBoostClassifier(n_estimators=2, population_size=10, generations=2, cat_features=[0], random_state=42).fit(df_cat, np.array([0, 1, 0] * 20))


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, (m - rank_i) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def compute_suite_stats(matrix: np.ndarray, model_names: list[str], higher_is_better: bool = True, ref_idx: int = 4):
    """
    matrix: shape (N_datasets, k_models) of mean scores rounded/raw.
    Returns dict with mean_vals, mean_ranks, friedman_chi2, friedman_p, nemenyi_cd, pairwise.
    """
    n_ds, k = matrix.shape
    ranks = np.zeros_like(matrix, dtype=float)
    for i in range(n_ds):
        vals = -matrix[i] if higher_is_better else matrix[i]
        ranks[i] = rankdata(vals, method="average")
    mean_ranks = np.mean(ranks, axis=0)
    chi2, f_p = friedmanchisquare(*[matrix[:, j] for j in range(k)])
    q_005 = 2.728  # exact Studentized range q_0.05 / sqrt(2) critical factor for k=5
    cd = q_005 * np.sqrt(k * (k + 1) / (6.0 * n_ds))

    pairwise = []
    raw_ps = []
    other_idxs = [j for j in range(k) if j != ref_idx]
    for j in other_idxs:
        diff = matrix[:, ref_idx] - matrix[:, j]
        if np.allclose(diff, 0.0):
            stat, p_val = 0.0, 1.0
        else:
            stat, p_val = wilcoxon(matrix[:, ref_idx], matrix[:, j], alternative="two-sided", zero_method="wilcox")
        raw_ps.append(float(p_val))
        pairwise.append({
            "baseline": model_names[j],
            "rank_diff": float(mean_ranks[j] - mean_ranks[ref_idx]),
            "nemenyi_sig": bool((mean_ranks[j] - mean_ranks[ref_idx]) > cd or (mean_ranks[ref_idx] - mean_ranks[j]) > cd),
            "wilcoxon_W": float(stat),
            "raw_p": float(p_val),
        })
    holm_ps = holm_bonferroni(raw_ps)
    for row, hp in zip(pairwise, holm_ps):
        row["holm_p"] = float(hp)

    return {
        "n_datasets": n_ds,
        "mean_scores": [float(np.mean(matrix[:, j])) for j in range(k)],
        "mean_ranks": [float(r) for r in mean_ranks],
        "friedman_chi2": float(chi2),
        "friedman_p": float(f_p),
        "nemenyi_cd": float(cd),
        "pairwise_vs_genboost": pairwise,
    }


def eval_binary_or_multiclass(bundle, is_multiclass: bool = False):
    models_order = ["CART", "XGBoost", "LightGBM", "CatBoost", "GenBoost"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_df, y, cat_cols = bundle.X_df, bundle.y, bundle.cat_cols
    n_classes = int(len(np.unique(y)))

    primary = {m: [] for m in models_order}
    secondary = {m: [] for m in models_order}
    times = {m: [] for m in models_order}

    for tr_idx, te_idx in skf.split(X_df, y):
        X_tr_df, X_te_df = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        X_tr_num, X_te_num = prepare_baseline_matrices(X_tr_df, X_te_df, cat_cols)

        xgb_kw = {"n_estimators": 30, "max_depth": 4, "learning_rate": 0.10, "random_state": 42}
        if is_multiclass:
            xgb_kw["eval_metric"] = "mlogloss"
        else:
            xgb_kw["eval_metric"] = "logloss"

        configs = [
            ("CART", DecisionTreeClassifier(max_depth=5, random_state=42), X_tr_num, X_te_num),
            ("XGBoost", XGBClassifier(**xgb_kw), X_tr_num, X_te_num),
            ("LightGBM", LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, verbose=-1), X_tr_num, X_te_num),
            ("CatBoost", CatBoostClassifier(iterations=30, depth=4, learning_rate=0.10, random_seed=42, verbose=0), X_tr_num, X_te_num),
            ("GenBoost", GenBoostClassifier(n_estimators=30, learning_rate=0.10, max_nodes=15, population_size=60, generations=15, cat_features=cat_cols, random_state=42, verbose=False), X_tr_df, X_te_df),
        ]

        for mname, est, Xtr_in, Xte_in in configs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t0 = time.perf_counter()
                est.fit(Xtr_in, y_tr)
                dt = time.perf_counter() - t0
                preds = est.predict(Xte_in)
                acc = accuracy_score(y_te, preds) * 100.0
                if is_multiclass:
                    sec = f1_score(y_te, preds, average="macro")
                else:
                    probs = est.predict_proba(Xte_in)[:, 1]
                    sec = roc_auc_score(y_te, probs)
            primary[mname].append(float(acc))
            secondary[mname].append(float(sec))
            times[mname].append(float(dt))

    return {
        "slug": bundle.slug,
        "name": bundle.name,
        "short_name": bundle.short_name,
        "n": int(len(y)),
        "d": int(X_df.shape[1]),
        "n_classes": n_classes,
        "primary_metric": "Accuracy (%)",
        "secondary_metric": "Macro-F1" if is_multiclass else "AUC-ROC",
        "results": {
            m: {
                "primary_mean": float(np.mean(primary[m])),
                "primary_std": float(np.std(primary[m])),
                "secondary_mean": float(np.mean(secondary[m])),
                "secondary_std": float(np.std(secondary[m])),
                "time_mean": float(np.mean(times[m])),
            }
            for m in models_order
        },
    }


def eval_regression(bundle):
    models_order = ["CART", "XGBoost", "LightGBM", "CatBoost", "GenBoost"]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    X_df, y, cat_cols = bundle.X_df, bundle.y, bundle.cat_cols

    r2s = {m: [] for m in models_order}
    rmses = {m: [] for m in models_order}
    times = {m: [] for m in models_order}
    active_leaf_counts = []

    for tr_idx, te_idx in kf.split(X_df):
        X_tr_df, X_te_df = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        X_tr_num, X_te_num = prepare_baseline_matrices(X_tr_df, X_te_df, cat_cols)

        configs = [
            ("CART", DecisionTreeRegressor(max_depth=5, random_state=42), X_tr_num, X_te_num),
            ("XGBoost", XGBRegressor(n_estimators=30, max_depth=4, learning_rate=0.15, random_state=42), X_tr_num, X_te_num),
            ("LightGBM", LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.15, random_state=42, verbose=-1), X_tr_num, X_te_num),
            ("CatBoost", CatBoostRegressor(iterations=30, depth=4, learning_rate=0.15, random_seed=42, verbose=0), X_tr_num, X_te_num),
            ("GenBoost", GenBoostRegressor(n_estimators=30, learning_rate=0.15, max_nodes=25, population_size=60, generations=15, cat_features=cat_cols, random_state=42, verbose=False), X_tr_df, X_te_df),
        ]

        for mname, est, Xtr_in, Xte_in in configs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t0 = time.perf_counter()
                est.fit(Xtr_in, y_tr)
                dt = time.perf_counter() - t0
                preds = est.predict(Xte_in)
                r2 = r2_score(y_te, preds)
                rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
            r2s[mname].append(float(r2))
            rmses[mname].append(float(rmse))
            times[mname].append(float(dt))
            if mname == "GenBoost" and bundle.slug == "california_housing":
                for t in est.trees_:
                    leaves, _ = get_tree_topology(t["feature_matrix"], t["left_child_matrix"], t["right_child_matrix"], 25)
                    active_leaf_counts.append(len(leaves))

    out = {
        "slug": bundle.slug,
        "name": bundle.name,
        "short_name": bundle.short_name,
        "n": int(len(y)),
        "d": int(X_df.shape[1]),
        "primary_metric": "R2",
        "secondary_metric": "RMSE",
        "results": {
            m: {
                "primary_mean": float(np.mean(r2s[m])),
                "primary_std": float(np.std(r2s[m])),
                "secondary_mean": float(np.mean(rmses[m])),
                "secondary_std": float(np.std(rmses[m])),
                "time_mean": float(np.mean(times[m])),
            }
            for m in models_order
        },
    }
    if active_leaf_counts:
        out["active_leaves"] = {
            "mean": float(np.mean(active_leaf_counts)),
            "std": float(np.std(active_leaf_counts)),
            "min": int(np.min(active_leaf_counts)),
            "max": int(np.max(active_leaf_counts)),
            "n_trees": len(active_leaf_counts),
        }
    return out


def run_ablation(bundles):
    """Compares Axis-Aligned (oblique=False) vs. Oblique (oblique=True) GenBoost on 3 benchmarks."""
    target_slugs = ["rotated_diagonal", "wdbc", "titanic"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ablation = []
    all_axis_acc, all_obl_acc = [], []

    for slug in target_slugs:
        b = [x for x in bundles if x.slug == slug][0]
        X_df, y, cat_cols = b.X_df, b.y, b.cat_cols
        rows = {"CART": [], "XGBoost": [], "LightGBM": [], "GenBoost_Axis": [], "GenBoost_Oblique": []}
        aucs = {"CART": [], "XGBoost": [], "LightGBM": [], "GenBoost_Axis": [], "GenBoost_Oblique": []}

        for tr_idx, te_idx in skf.split(X_df, y):
            X_tr_df, X_te_df = X_df.iloc[tr_idx], X_df.iloc[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            X_tr_num, X_te_num = prepare_baseline_matrices(X_tr_df, X_te_df, cat_cols)
            configs = [
                ("CART", DecisionTreeClassifier(max_depth=5, random_state=42), X_tr_num, X_te_num),
                ("XGBoost", XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, eval_metric="logloss", random_state=42), X_tr_num, X_te_num),
                ("LightGBM", LGBMClassifier(n_estimators=30, max_depth=4, learning_rate=0.10, random_state=42, verbose=-1), X_tr_num, X_te_num),
                ("GenBoost_Axis", GenBoostClassifier(n_estimators=30, learning_rate=0.10, max_nodes=15, population_size=60, generations=15, oblique=False, cat_features=cat_cols, random_state=42, verbose=False), X_tr_df, X_te_df),
                ("GenBoost_Oblique", GenBoostClassifier(n_estimators=30, learning_rate=0.10, max_nodes=15, population_size=60, generations=15, oblique=True, cat_features=cat_cols, random_state=42, verbose=False), X_tr_df, X_te_df),
            ]
            for name, est, Xtr_in, Xte_in in configs:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(Xtr_in, y_tr)
                    p = est.predict(Xte_in)
                    pr = est.predict_proba(Xte_in)[:, 1]
                rows[name].append(accuracy_score(y_te, p) * 100.0)
                aucs[name].append(roc_auc_score(y_te, pr))

        all_axis_acc.extend(rows["GenBoost_Axis"])
        all_obl_acc.extend(rows["GenBoost_Oblique"])
        ablation.append({
            "slug": b.slug,
            "name": b.name,
            "variants": {
                k: {
                    "acc_mean": float(np.mean(rows[k])),
                    "acc_std": float(np.std(rows[k])),
                    "auc_mean": float(np.mean(aucs[k])),
                    "auc_std": float(np.std(aucs[k])),
                }
                for k in rows
            },
        })

    w_stat, p_one = wilcoxon(all_obl_acc, all_axis_acc, alternative="greater", zero_method="wilcox")
    return {
        "datasets": ablation,
        "paired_15folds_mean_diff_pct": float(np.mean(np.array(all_obl_acc) - np.array(all_axis_acc))),
        "wilcoxon_W_greater": float(w_stat),
        "p_one_sided": float(p_one),
    }


def main():
    print("=" * 72)
    print("  GENBOOST 30-DATASET FIXED-BUDGET 5-FOLD CV BENCHMARK SUITE")
    print("=" * 72)
    warmup_jit()
    bundles = load_all_datasets()
    models_order = ["CART", "XGBoost", "LightGBM", "CatBoost", "GenBoost"]

    binary_res, multiclass_res, regression_res = [], [], []
    for i, b in enumerate(bundles, 1):
        t0 = time.perf_counter()
        if b.task == "binary":
            res = eval_binary_or_multiclass(b, is_multiclass=False)
            binary_res.append(res)
            m1, m2 = res["results"]["GenBoost"]["primary_mean"], res["results"]["GenBoost"]["secondary_mean"]
            print(f"[{i:2d}/30][BIN ] {b.short_name:18s} | GenBoost Acc={m1:6.2f}% AUC={m2:.4f} ({time.perf_counter()-t0:.1f}s)")
        elif b.task == "multiclass":
            res = eval_binary_or_multiclass(b, is_multiclass=True)
            multiclass_res.append(res)
            m1, m2 = res["results"]["GenBoost"]["primary_mean"], res["results"]["GenBoost"]["secondary_mean"]
            print(f"[{i:2d}/30][MC  ] {b.short_name:18s} | GenBoost Acc={m1:6.2f}% F1 ={m2:.4f} ({time.perf_counter()-t0:.1f}s)")
        elif b.task == "regression":
            res = eval_regression(b)
            regression_res.append(res)
            m1, m2 = res["results"]["GenBoost"]["primary_mean"], res["results"]["GenBoost"]["secondary_mean"]
            print(f"[{i:2d}/30][REG ] {b.short_name:18s} | GenBoost R2 ={m1:6.4f}  RMSE={m2:7.4f} ({time.perf_counter()-t0:.1f}s)")
        else:
            print(f"[{i:2d}/30][ABL ] {b.short_name:18s} | Scheduled in ablation step.")

    print("\nRunning 3-dataset Oblique Ablation (Rotated Diagonal, WDBC, Titanic)...")
    ablation_res = run_ablation(bundles)

    # Aggregate non-parametric statistics (rounded to 2 dec for Acc, 4 dec for AUC/F1/R2/RMSE)
    bin_acc_mat = np.array([[round(r["results"][m]["primary_mean"], 2) for m in models_order] for r in binary_res])
    bin_auc_mat = np.array([[round(r["results"][m]["secondary_mean"], 4) for m in models_order] for r in binary_res])
    mc_acc_mat = np.array([[round(r["results"][m]["primary_mean"], 2) for m in models_order] for r in multiclass_res])
    mc_f1_mat = np.array([[round(r["results"][m]["secondary_mean"], 4) for m in models_order] for r in multiclass_res])
    reg_r2_mat = np.array([[round(r["results"][m]["primary_mean"], 4) for m in models_order] for r in regression_res])
    reg_rmse_mat = np.array([[round(r["results"][m]["secondary_mean"], 4) for m in models_order] for r in regression_res])

    stats = {
        "binary_acc": compute_suite_stats(bin_acc_mat, models_order, higher_is_better=True),
        "binary_auc": compute_suite_stats(bin_auc_mat, models_order, higher_is_better=True),
        "multiclass_acc": compute_suite_stats(mc_acc_mat, models_order, higher_is_better=True),
        "multiclass_f1": compute_suite_stats(mc_f1_mat, models_order, higher_is_better=True),
        "regression_r2": compute_suite_stats(reg_r2_mat, models_order, higher_is_better=True),
        "regression_rmse": compute_suite_stats(reg_rmse_mat, models_order, higher_is_better=False),
    }

    payload = {
        "models": models_order,
        "binary": binary_res,
        "multiclass": multiclass_res,
        "regression": regression_res,
        "ablation": ablation_res,
        "stats": stats,
    }

    out_dir = os.path.dirname(__file__)
    json_path = os.path.join(out_dir, "results_30datasets.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Write clean human-readable Markdown report
    lines = ["# GenBoost 30-Dataset Fixed-Budget 5-Fold CV Results\n"]
    lines.append("## 1. Binary Classification (15 Datasets, M=30, eta=0.10)\n")
    lines.append("| Dataset | CART Acc / AUC | XGBoost Acc / AUC | LightGBM Acc / AUC | CatBoost Acc / AUC | GenBoost Acc / AUC |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in binary_res:
        cells = []
        for m in models_order:
            d = r["results"][m]
            cells.append(f"{d['primary_mean']:.2f}±{d['primary_std']:.2f} / {d['secondary_mean']:.4f}±{d['secondary_std']:.4f} ({d['time_mean']:.3f}s)")
        lines.append(f"| {r['short_name']} | " + " | ".join(cells) + " |")
    lines.append(
        f"| **Mean Acc / Rank** | {stats['binary_acc']['mean_scores'][0]:.2f} ({stats['binary_acc']['mean_ranks'][0]:.2f}) | "
        f"{stats['binary_acc']['mean_scores'][1]:.2f} ({stats['binary_acc']['mean_ranks'][1]:.2f}) | "
        f"{stats['binary_acc']['mean_scores'][2]:.2f} ({stats['binary_acc']['mean_ranks'][2]:.2f}) | "
        f"{stats['binary_acc']['mean_scores'][3]:.2f} ({stats['binary_acc']['mean_ranks'][3]:.2f}) | "
        f"{stats['binary_acc']['mean_scores'][4]:.2f} ({stats['binary_acc']['mean_ranks'][4]:.2f}) |"
    )
    lines.append(
        f"| **Mean AUC / Rank** | {stats['binary_auc']['mean_scores'][0]:.4f} ({stats['binary_auc']['mean_ranks'][0]:.2f}) | "
        f"{stats['binary_auc']['mean_scores'][1]:.4f} ({stats['binary_auc']['mean_ranks'][1]:.2f}) | "
        f"{stats['binary_auc']['mean_scores'][2]:.4f} ({stats['binary_auc']['mean_ranks'][2]:.2f}) | "
        f"{stats['binary_auc']['mean_scores'][3]:.4f} ({stats['binary_auc']['mean_ranks'][3]:.2f}) | "
        f"{stats['binary_auc']['mean_scores'][4]:.4f} ({stats['binary_auc']['mean_ranks'][4]:.2f}) |"
    )

    lines.append("\n## 2. Multi-Class Classification (7 Datasets, M=30, eta=0.10)\n")
    lines.append("| Dataset (C) | CART | XGBoost | LightGBM | CatBoost | GenBoost |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in multiclass_res:
        cells = []
        for m in models_order:
            d = r["results"][m]
            cells.append(f"{d['primary_mean']:.2f} / {d['secondary_mean']:.4f} ({d['time_mean']:.3f}s)")
        lines.append(f"| {r['short_name']} ({r['n_classes']}) | " + " | ".join(cells) + " |")

    lines.append("\n## 3. Continuous Regression (7 Datasets, M=30, eta=0.15)\n")
    lines.append("| Dataset | CART R2 / RMSE | XGBoost R2 / RMSE | LightGBM R2 / RMSE | CatBoost R2 / RMSE | GenBoost R2 / RMSE |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in regression_res:
        cells = []
        for m in models_order:
            d = r["results"][m]
            cells.append(f"{d['primary_mean']:.4f} / {d['secondary_mean']:.4f} ({d['time_mean']:.3f}s)")
        lines.append(f"| {r['short_name']} | " + " | ".join(cells) + " |")

    lines.append("\n## 4. Non-Parametric Statistical Tests\n")
    for k, st in stats.items():
        lines.append(f"- **{k}** (N={st['n_datasets']}): Friedman chi2={st['friedman_chi2']:.4f}, p={st['friedman_p']:.4e}, Nemenyi CD={st['nemenyi_cd']:.4f}, Ranks={dict(zip(models_order, [round(x, 2) for x in st['mean_ranks']]))}")
        for pw in st["pairwise_vs_genboost"]:
            lines.append(f"  - vs {pw['baseline']}: rank_diff={pw['rank_diff']:+.2f}, nemenyi_sig={pw['nemenyi_sig']}, W={pw['wilcoxon_W']:.1f}, raw_p={pw['raw_p']:.4f}, holm_p={pw['holm_p']:.4f}")

    lines.append("\n## 5. Ablation & California Leaves\n")
    lines.append(f"- Paired 15-fold Oblique gain: {ablation_res['paired_15folds_mean_diff_pct']:+.2f}%, W={ablation_res['wilcoxon_W_greater']:.2f}, one-sided p={ablation_res['p_one_sided']:.4f}")
    for r in regression_res:
        if "active_leaves" in r:
            al = r["active_leaves"]
            lines.append(f"- California Housing active leaves ({al['n_trees']} trees): {al['mean']:.2f} ± {al['std']:.2f} (range {al['min']}..{al['max']})")

    md_path = os.path.join(out_dir, "results_30datasets.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved: {json_path}\nSaved: {md_path}")


if __name__ == "__main__":
    main()
