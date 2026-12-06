"""
Generates All-13-Dataset Supplementary SHAP vs. Oblique Structural Gain Analysis
==============================================================================

Produces:
1. benchmarks/supplementary_shap_summary.md (Spearman rho, p-value, Top-k overlap across all 13 datasets)
2. thesis/figures/supp_shap_<slug>.png (13 publication-quality 2x1 A4 figures, 300 DPI RGB)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import PALETTE, apply_pub_style, despine, make_diverging_cmap, save_pub_fig
from genboost import GenBoostClassifier, GenBoostRegressor

apply_pub_style()
FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thesis", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)


def compute_permutation_shap_all(model, X_explain, X_bg, is_multiclass=False, n_permutations=20, random_state=42):
    """Monte Carlo Permutation Shapley values on model.predict_raw(X)."""
    rng = np.random.default_rng(random_state)
    X_exp_arr = np.asarray(X_explain, dtype=object if np.asarray(X_explain).dtype == object else np.float32)
    X_bg_arr = np.asarray(X_bg, dtype=X_exp_arr.dtype)
    n_samples, n_features = X_exp_arr.shape
    n_bg = len(X_bg_arr)

    sample_out = model.predict_raw(X_exp_arr[:2])
    if is_multiclass or (sample_out.ndim == 2 and sample_out.shape[1] > 1):
        n_classes = sample_out.shape[1]
        shap_vals = np.zeros((n_samples, n_features, n_classes), dtype=np.float64)
    else:
        shap_vals = np.zeros((n_samples, n_features), dtype=np.float64)

    for _ in range(n_permutations):
        bg_idx = rng.integers(0, n_bg, size=n_samples)
        X_curr = X_bg_arr[bg_idx].copy()
        perm = rng.permutation(n_features)
        prev_pred = model.predict_raw(X_curr)
        for feat in perm:
            X_curr[:, feat] = X_exp_arr[:, feat]
            new_pred = model.predict_raw(X_curr)
            shap_vals[:, feat] += (new_pred - prev_pred)
            prev_pred = new_pred

    shap_vals /= float(n_permutations)
    return shap_vals


def _load_all_13_datasets():
    datasets = []

    # 1. Titanic Survival
    tit = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df_t = tit.frame.drop(["name", "ticket", "cabin", "boat", "body", "home.dest"], axis=1).dropna(subset=["survived"])
    y_t = df_t["survived"].astype(int).values
    X_t = df_t.drop("survived", axis=1)
    X_t["sex"] = X_t["sex"].astype(str)
    X_t["embarked"] = X_t["embarked"].astype(str)
    datasets.append(("titanic", "Titanic Survival", "Binary", list(X_t.columns), X_t.values, y_t, [1, 6]))

    # 2. German Credit Risk
    cred = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df_g = cred.frame
    y_g = (df_g["class"] == "good").astype(int).values
    X_g = df_g.drop("class", axis=1)
    cat_g = []
    for i, c in enumerate(X_g.columns):
        if X_g[c].dtype == "object" or str(X_g[c].dtype) == "category":
            X_g[c] = X_g[c].astype(str)
            cat_g.append(i)
    datasets.append(("german_credit", "German Credit Risk", "Binary", list(X_g.columns), X_g.values, y_g, cat_g))

    # 3. Wisconsin Breast Cancer (WDBC)
    bc = load_breast_cancer()
    datasets.append(("wdbc", "Breast Cancer (WDBC)", "Binary", list(bc.feature_names), bc.data.astype(np.float32), bc.target, None))

    # 4. Banknote Authentication
    bn = fetch_openml("banknote-authentication", version=1, as_frame=True, parser="auto")
    df_b = bn.frame
    X_b = df_b.drop("Class", axis=1)
    datasets.append(("banknote", "Banknote Authentication", "Binary", list(X_b.columns), X_b.values.astype(np.float32), (df_b["Class"].astype(str) == "2").astype(int).values, None))

    # 5. Ionosphere Radar
    io = fetch_openml("ionosphere", version=1, as_frame=True, parser="auto")
    df_i = io.frame
    X_i = df_i.drop("class", axis=1)
    datasets.append(("ionosphere", "Ionosphere Radar", "Binary", list(X_i.columns), X_i.values.astype(np.float32), (df_i["class"].astype(str) == "g").astype(int).values, None))

    # 6. Pima Indians Diabetes
    pi = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df_p = pi.frame
    X_p = df_p.drop("class", axis=1)
    datasets.append(("pima", "Pima Indians Diabetes", "Binary", list(X_p.columns), X_p.values.astype(np.float32), (df_p["class"] == "tested_positive").astype(int).values, None))

    # 7. Synthetic Non-Linear XOR
    rng = np.random.default_rng(42)
    X_x = rng.uniform(-2.5, 2.5, size=(1200, 2)).astype(np.float32)
    y_x = ((X_x[:, 0] * X_x[:, 1]) > 0).astype(int)
    fl = rng.random(1200) < 0.08
    y_x[fl] = 1 - y_x[fl]
    datasets.append(("xor", "Synthetic Non-Linear XOR", "Binary", ["x1", "x2"], X_x, y_x, None))

    # 8. Rotated Diagonal
    rng_r = np.random.default_rng(42)
    X_r = rng_r.uniform(-3.0, 3.0, size=(1500, 2)).astype(np.float32)
    y_r = ((X_r[:, 0] + 1.5 * X_r[:, 1]) > 0).astype(int)
    fl_r = rng_r.random(1500) < 0.04
    y_r[fl_r] = 1 - y_r[fl_r]
    datasets.append(("rotated_diagonal", "Rotated Diagonal", "Binary", ["x1", "x2"], X_r, y_r, None))

    # 9. Iris
    ir = load_iris()
    datasets.append(("iris", "Iris", "Multi-Class", list(ir.feature_names), ir.data.astype(np.float32), ir.target, None))

    # 10. Wine
    wi = load_wine()
    datasets.append(("wine", "Wine Recognition", "Multi-Class", list(wi.feature_names), wi.data.astype(np.float32), wi.target, None))

    # 11. Optical Digits
    dg = load_digits()
    datasets.append(("digits", "Optical Handwritten Digits", "Multi-Class", [f"px_{i}" for i in range(64)], dg.data.astype(np.float32), dg.target, None))

    # 12. California Housing
    ca = fetch_california_housing()
    rng_c = np.random.default_rng(42)
    idx_c = rng_c.choice(len(ca.target), size=2500, replace=False)
    datasets.append(("california_housing", "California Housing", "Regression", list(ca.feature_names), ca.data[idx_c].astype(np.float32), ca.target[idx_c].astype(np.float32), None))

    # 13. Diabetes Progression
    db = load_diabetes()
    datasets.append(("diabetes_reg", "Diabetes Progression", "Regression", list(db.feature_names), db.data.astype(np.float32), db.target.astype(np.float32), None))

    return datasets


def run_supplementary_shap():
    summary_rows = []
    cmap = make_diverging_cmap()

    for slug, title, task, feat_names, X, y, cat_cols in _load_all_13_datasets():
        print(f"---> Processing SHAP vs Gain for: {title} ({task}, d={X.shape[1]})")
        if task == "Regression":
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
            model = GenBoostRegressor(
                n_estimators=30, learning_rate=0.15, population_size=60, generations=15,
                max_nodes=25, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
            )
            model.fit(X_tr, y_tr)
            is_mc = False
        else:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
            model = GenBoostClassifier(
                n_estimators=30, learning_rate=0.10, population_size=60, generations=15,
                max_nodes=15, oblique=True, cat_features=cat_cols, random_state=42, verbose=False
            )
            model.fit(X_tr, y_tr)
            is_mc = (task == "Multi-Class")

        X_bg = X_tr[:min(80, len(X_tr))]
        shap_vals = compute_permutation_shap_all(model, X_te, X_bg, is_multiclass=is_mc, n_permutations=20, random_state=42)

        if is_mc:
            mean_abs_shap = np.mean(np.abs(shap_vals), axis=(0, 2))
            preds_cls = model.predict(X_te)
            class_to_idx = {c: i for i, c in enumerate(model.classes_)}
            pred_idx = np.array([class_to_idx[c] for c in preds_cls])
            shap_beeswarm = shap_vals[np.arange(len(X_te)), :, pred_idx]
            bee_xlabel = "SHAP Value (Impact on Predicted Class Logit)"
        elif task == "Regression":
            mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
            shap_beeswarm = shap_vals
            bee_xlabel = "SHAP Value (Impact on Predicted Target)"
        else:
            mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
            shap_beeswarm = shap_vals
            bee_xlabel = "SHAP Value (Impact on Log-Odds Margin)"

        mean_abs_shap_norm = mean_abs_shap / (np.sum(mean_abs_shap) + 1e-12)
        gain_imp = model.feature_importances_

        d = X.shape[1]
        if d >= 3:
            rho, p_val = spearmanr(mean_abs_shap_norm, gain_imp)
        else:
            # 2-feature rank match
            rho = 1.0 if (np.argmax(mean_abs_shap_norm) == np.argmax(gain_imp)) else -1.0
            p_val = np.nan

        k_ov = min(3, d)
        top_shap = set(np.argsort(mean_abs_shap_norm)[::-1][:k_ov])
        top_gain = set(np.argsort(gain_imp)[::-1][:k_ov])
        overlap = len(top_shap & top_gain)

        summary_rows.append({
            "Slug": slug, "Dataset": title, "Task": task,
            "Features (d)": d, "Test Samples (n_te)": len(X_te),
            "Spearman rho": f"{rho:.3f}",
            "p-value": f"{p_val:.4e}" if not np.isnan(p_val) else "--",
            f"Top-{k_ov} Overlap": f"{overlap}/{k_ov}",
        })
        print(f"     n_te={len(X_te)}, Spearman rho={rho:.3f}, Top-{k_ov} overlap={overlap}/{k_ov}")

        # Generate 2x1 A4-legible supplementary figure
        X_te_enc, _, _ = model.encoder_.transform(X_te)
        top_k = min(10, d)
        top_indices = np.argsort(mean_abs_shap_norm)[::-1][:top_k][::-1]
        top_names = [str(feat_names[i])[:24] for i in top_indices]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 8.0), dpi=300)
        despine(ax1)
        despine(ax2)

        rng_j = np.random.default_rng(42)
        ax1.axvline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=1.1, zorder=1)
        sc = None
        for row_pos, feat_idx in enumerate(top_indices):
            sv = shap_beeswarm[:, feat_idx]
            fv = X_te_enc[:, feat_idx].astype(np.float64)
            finite_fv = fv[np.isfinite(fv)]
            if len(finite_fv) > 0:
                p5, p95 = np.percentile(finite_fv, 5), np.percentile(finite_fv, 95)
                fv_norm = np.where(np.isfinite(fv), np.clip((fv - p5) / (p95 - p5 + 1e-8), 0.0, 1.0), 0.5)
            else:
                fv_norm = np.full_like(sv, 0.5)
            jitter = np.clip(rng_j.normal(0.0, 0.12, size=len(sv)), -0.30, 0.30)
            sc = ax1.scatter(sv, np.full_like(sv, row_pos) + jitter, c=fv_norm, cmap=cmap, s=16, alpha=0.82, edgecolors="none", zorder=3)

        ax1.set_yticks(range(top_k))
        ax1.set_yticklabels(top_names, fontsize=9.8, color=PALETTE["charcoal"])
        ax1.set_xlabel(bee_xlabel, fontsize=10.2, color=PALETTE["charcoal"])
        ax1.set_title(f"(a) {title}: Local SHAP Summary (n_test = {len(X_te)})", fontsize=11.0, fontweight="bold", pad=8)
        ax1.grid(axis="x")
        if sc is not None:
            cbar = plt.colorbar(sc, ax=ax1, pad=0.02, aspect=26)
            cbar.set_ticks([0.0, 0.5, 1.0])
            cbar.set_ticklabels(["Low", "Mid", "High"])
            cbar.set_label("Normalized Feature Value", fontsize=9.2)

        y_pos = np.arange(top_k)
        bar_h = 0.36
        ax2.barh(y_pos + bar_h / 2, mean_abs_shap_norm[top_indices], height=bar_h, color=PALETTE["navy"],
                 edgecolor=PALETTE["charcoal"], linewidth=0.6, alpha=0.90, label=r"Normalized Mean $|\mathrm{SHAP}|$")
        ax2.barh(y_pos - bar_h / 2, gain_imp[top_indices], height=bar_h, color=PALETTE["ochre"],
                 edgecolor=PALETTE["charcoal"], linewidth=0.6, alpha=0.88, label=r"Oblique Structural Gain ($\mathcal{I}_f$)")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(top_names, fontsize=9.8, color=PALETTE["charcoal"])
        ax2.set_xlabel("Normalized Relative Feature Importance", fontsize=10.2, color=PALETTE["charcoal"])
        ax2.set_title(rf"(b) Global Mean $|\mathrm{{SHAP}}|$ vs. $\mathcal{{I}}_f$ (Spearman $\rho = {rho:.3f}$)", fontsize=11.0, fontweight="bold", pad=8)
        ax2.legend(loc="lower right", fontsize=9.2)
        ax2.grid(axis="x")

        plt.tight_layout(h_pad=2.2)
        out_fig = os.path.join(FIG_DIR, f"supp_shap_{slug}.png")
        save_pub_fig(fig, out_fig, dpi=300)

    out_md = os.path.join(os.path.dirname(__file__), "supplementary_shap_summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# All-13-Dataset SHAP vs. Oblique Structural Gain Summary\n\n")
        f.write("| Dataset | Task | d | n_test | Spearman rho | p-value | Top-k Overlap |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for r in summary_rows:
            k_ov = min(3, r["Features (d)"])
            f.write(
                f"| {r['Dataset']} | {r['Task']} | {r['Features (d)']} | {r['Test Samples (n_te)']} | "
                f"{r['Spearman rho']} | {r['p-value']} | {r[f'Top-{k_ov} Overlap']} |\n"
            )
    print(f"\n[OK] Saved supplementary SHAP summary to: {out_md}")


if __name__ == "__main__":
    run_supplementary_shap()
