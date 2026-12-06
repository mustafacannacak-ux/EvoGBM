"""
Equal-Budget Nested 5-Fold Cross-Validation HPO Benchmark (15 Binary Datasets)
==============================================================================

Compares CART, XGBoost, LightGBM, CatBoost, and GenBoost across all 15 binary
classification datasets from `datasets_30.py` using identical outer 5-fold
StratifiedKFold splits and inner 3-fold StratifiedKFold hyperparameter tuning
with an identical 12-candidate search budget per model family.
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
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.datasets_30 import load_all_datasets, prepare_baseline_matrices
from genboost import GenBoostClassifier


def get_candidate_grids(cat_cols):
    """Exactly 12 hyperparameter candidates per model family."""
    cart_grid = [
        {"max_depth": md, "min_samples_leaf": msl, "random_state": 42}
        for md in [3, 4, 5, 7, 10, None]
        for msl in [1, 5]
    ]
    xgb_grid = [
        {"n_estimators": ne, "max_depth": md, "learning_rate": lr, "random_state": 42, "eval_metric": "logloss"}
        for ne in [30, 60]
        for md in [3, 4, 6]
        for lr in [0.05, 0.15]
    ]
    lgb_grid = [
        {"n_estimators": ne, "max_depth": md, "learning_rate": lr, "random_state": 42, "verbose": -1}
        for ne in [30, 60]
        for md in [3, 4, 6]
        for lr in [0.05, 0.15]
    ]
    cat_grid = [
        {"iterations": ne, "depth": md, "learning_rate": lr, "random_seed": 42, "verbose": 0}
        for ne in [30, 60]
        for md in [3, 4, 6]
        for lr in [0.05, 0.15]
    ]
    gen_grid = [
        {
            "n_estimators": ne, "max_nodes": mn, "learning_rate": lr,
            "population_size": 60, "generations": 15, "oblique": True,
            "cat_features": cat_cols, "random_state": 42, "verbose": False,
        }
        for ne in [30, 60]
        for mn in [7, 15, 31]
        for lr in [0.05, 0.15]
    ]
    return {
        "CART": (DecisionTreeClassifier, cart_grid, "num"),
        "XGBoost": (XGBClassifier, xgb_grid, "num"),
        "LightGBM": (LGBMClassifier, lgb_grid, "num"),
        "CatBoost": (CatBoostClassifier, cat_grid, "num"),
        "GenBoost": (GenBoostClassifier, gen_grid, "raw"),
    }


def warmup():
    Xc, yc = load_breast_cancer(return_X_y=True)
    GenBoostClassifier(n_estimators=2, population_size=10, generations=2, random_state=42).fit(Xc[:60], yc[:60])
    df_cat = pd.DataFrame({"c": ["a", "b", "c"] * 20, "x": np.arange(60, dtype=np.float32)})
    y_cat = np.array([0, 1, 0] * 20)
    GenBoostClassifier(n_estimators=2, population_size=10, generations=2, cat_features=[0], random_state=42).fit(df_cat, y_cat)


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for r_i, o_i in enumerate(order):
        val = pvals[o_i] * (m - r_i)
        running_max = max(running_max, val)
        adj[o_i] = min(1.0, running_max)
    return adj


def run_nested_hpo():
    warmup()
    bundles = load_all_datasets(tasks=["binary"])
    assert len(bundles) == 15, f"Expected 15 binary datasets, got {len(bundles)}"
    model_order = ["CART", "XGBoost", "LightGBM", "CatBoost", "GenBoost"]
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    acc_matrix, auc_matrix = [], []
    dataset_records = []
    report_rows = []

    for idx_ds, b in enumerate(bundles, 1):
        print(f"\n===> [{idx_ds:2d}/15] Nested 5-Fold HPO: {b.name}")
        X_df, y, cat_cols = b.X_df, b.y, b.cat_cols
        grids = get_candidate_grids(cat_cols)
        res = {m: {"acc": [], "auc": [], "time": []} for m in model_order}

        for tr_idx, te_idx in outer_cv.split(X_df, y):
            X_tr_raw, X_te_raw = X_df.iloc[tr_idx], X_df.iloc[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]

            for m_name in model_order:
                cls, grid, d_type = grids[m_name]
                t0 = time.perf_counter()

                # Inner 3-fold CV selection maximizing ROC-AUC over 12 candidates
                best_score = -1.0
                best_params = grid[0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for params in grid:
                        in_scores = []
                        for in_tr, in_va in inner_cv.split(X_tr_raw, y_tr):
                            X_itr_df, X_iva_df = X_tr_raw.iloc[in_tr], X_tr_raw.iloc[in_va]
                            if d_type == "num":
                                X_in_tr, X_in_va = prepare_baseline_matrices(X_itr_df, X_iva_df, cat_cols)
                            else:
                                X_in_tr, X_in_va = X_itr_df, X_iva_df
                            est = cls(**params)
                            est.fit(X_in_tr, y_tr[in_tr])
                            in_probs = est.predict_proba(X_in_va)[:, 1]
                            in_scores.append(roc_auc_score(y_tr[in_va], in_probs))
                        mean_in = float(np.mean(in_scores))
                        if mean_in > best_score:
                            best_score = mean_in
                            best_params = params

                    # Outer refit & test evaluation
                    if d_type == "num":
                        X_out_tr, X_out_te = prepare_baseline_matrices(X_tr_raw, X_te_raw, cat_cols)
                    else:
                        X_out_tr, X_out_te = X_tr_raw, X_te_raw
                    final_est = cls(**best_params)
                    final_est.fit(X_out_tr, y_tr)
                    preds = final_est.predict(X_out_te)
                    probs = final_est.predict_proba(X_out_te)[:, 1]
                elapsed = time.perf_counter() - t0

                res[m_name]["acc"].append(accuracy_score(y_te, preds) * 100.0)
                res[m_name]["auc"].append(roc_auc_score(y_te, probs))
                res[m_name]["time"].append(elapsed)

        acc_matrix.append([round(float(np.mean(res[m]["acc"])), 2) for m in model_order])
        auc_matrix.append([round(float(np.mean(res[m]["auc"])), 4) for m in model_order])

        ds_entry = {"slug": b.slug, "name": b.name, "short_name": b.short_name, "results": {}}
        for m_name in model_order:
            a = np.array(res[m_name]["acc"])
            u = np.array(res[m_name]["auc"])
            tm = np.array(res[m_name]["time"])
            ds_entry["results"][m_name] = {
                "acc_mean": float(a.mean()), "acc_std": float(a.std()),
                "auc_mean": float(u.mean()), "auc_std": float(u.std()),
                "time_mean": float(tm.mean()),
            }
            row = {
                "Dataset": b.short_name,
                "Model": m_name,
                "Accuracy (%)": f"{a.mean():.2f} ± {a.std():.2f}",
                "AUC-ROC": f"{u.mean():.4f} ± {u.std():.4f}",
                "HPO+Refit Time (s/fold)": f"{tm.mean():.2f}",
            }
            report_rows.append(row)
            print(f"  * {m_name:<10} | Acc: {row['Accuracy (%)']:<15} | AUC: {row['AUC-ROC']:<17} | Time: {tm.mean():.2f}s/fold")
        dataset_records.append(ds_entry)

    acc_mat = np.array(acc_matrix)
    auc_mat = np.array(auc_matrix)
    mean_accs = np.mean(acc_mat, axis=0)
    mean_aucs = np.mean(auc_mat, axis=0)
    acc_ranks = np.mean([rankdata(-r, method="average") for r in acc_mat], axis=0)
    auc_ranks = np.mean([rankdata(-r, method="average") for r in auc_mat], axis=0)

    chi2_a, p_a = friedmanchisquare(*[acc_mat[:, j] for j in range(5)])
    chi2_u, p_u = friedmanchisquare(*[auc_mat[:, j] for j in range(5)])
    cd = 2.728 * np.sqrt(5 * 6 / (6.0 * len(bundles)))

    posthoc = {}
    lines = [
        "# Equal-Budget Nested 5-Fold CV HPO Benchmark Across 15 Binary Datasets (12 Candidates / Model)\n",
        "| Dataset | Model | Accuracy (%) | AUC-ROC | HPO+Refit Time (s/fold) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in report_rows:
        lines.append(f"| {r['Dataset']} | {r['Model']} | {r['Accuracy (%)']} | {r['AUC-ROC']} | {r['HPO+Refit Time (s/fold)']} |")

    lines.append("\n## Aggregate 15-Dataset Summary (Nested 5-Fold HPO)\n")
    lines.append("| Model | Mean Accuracy (%) | Mean AUC-ROC | Mean Rank (Acc) | Mean Rank (AUC) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for j, m in enumerate(model_order):
        lines.append(f"| {m} | {mean_accs[j]:.2f}% | {mean_aucs[j]:.4f} | {acc_ranks[j]:.2f} | {auc_ranks[j]:.2f} |")

    lines.append(f"\n- Friedman Acc (N=15): chi2 = {chi2_a:.4f}, p = {p_a:.4e} (Nemenyi CD = {cd:.4f})")
    lines.append(f"- Friedman AUC (N=15): chi2 = {chi2_u:.4f}, p = {p_u:.4e} (Nemenyi CD = {cd:.4f})")

    for label, mat, rk in [("Accuracy", acc_mat, acc_ranks), ("AUC-ROC", auc_mat, auc_ranks)]:
        raw_ps, pinfo = [], []
        for j in range(4):
            w_stat, p_val = wilcoxon(mat[:, 4], mat[:, j], zero_method="wilcox")
            raw_ps.append(float(p_val))
            pinfo.append((model_order[j], float(rk[j] - rk[4]), float(w_stat), float(p_val)))
        adj_ps = holm_bonferroni(raw_ps)
        posthoc[label] = []
        lines.append(f"\n### Post-Hoc vs GenBoost ({label})")
        for (mname, rdiff, wst, rp), ap in zip(pinfo, adj_ps):
            sig = bool(abs(rdiff) > cd)
            posthoc[label].append({"baseline": mname, "rank_diff": rdiff, "nemenyi_sig": sig, "wilcoxon_W": wst, "raw_p": rp, "holm_p": float(ap)})
            lines.append(f"- GenBoost vs {mname}: rank_diff={rdiff:+.2f} (sig={sig}), W={wst:.1f}, raw_p={rp:.4f}, holm_p={ap:.4f}")

    out_dir = os.path.dirname(__file__)
    with open(os.path.join(out_dir, "nested_hpo_results_15.json"), "w", encoding="utf-8") as f:
        json.dump({
            "models": model_order,
            "datasets": dataset_records,
            "mean_accs": mean_accs.tolist(),
            "mean_aucs": mean_aucs.tolist(),
            "acc_ranks": acc_ranks.tolist(),
            "auc_ranks": auc_ranks.tolist(),
            "friedman_acc": [float(chi2_a), float(p_a)],
            "friedman_auc": [float(chi2_u), float(p_u)],
            "nemenyi_cd": float(cd),
            "posthoc": posthoc,
        }, f, indent=2)

    out_path = os.path.join(out_dir, "nested_hpo_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[OK] Saved 15-dataset nested HPO results to: {out_path}")


if __name__ == "__main__":
    run_nested_hpo()
