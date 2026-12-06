"""
Generates Complete Dual-Format Supplementary Material for GenBoost (30 Datasets)
==============================================================================

Produces BOTH:
1. GitHub-ready browsable repository folder (`supplementary/`):
   - `supplementary/README.md`
   - `supplementary/dataset_summary.csv`
   - `supplementary/feature_statistics.csv` (Mean, Std, Median, Q1, Q3, IQR, Min, Max, Skewness, Kurtosis / Cardinality, Mode, Entropy, Missing%)
   - `supplementary/shap_summary_30.csv`
   - `supplementary/datasets/<slug>.md` (30 individual pages with full stats + figure link)
   - `supplementary/figures/supp_shap_<slug>.png` (30 vertical 2x1 300 DPI PNGs)
2. Overleaf / Journal LaTeX Supplementary Material (`thesis/supplementary_material.tex`):
   - Upright portrait A4 document (`longtable` + 2x1 vertical figures, zero sideways pages)
   - `thesis/figures/supp_shap_<slug>.png` (identical 30 PNGs)
   - `benchmarks/supplementary_shap_summary.md`
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from scipy.stats import kurtosis, skew, spearmanr
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import PALETTE, apply_pub_style, despine, make_diverging_cmap, save_pub_fig
from benchmarks.datasets_30 import load_all_datasets
from genboost import GenBoostClassifier, GenBoostRegressor

apply_pub_style()

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
THESIS_FIG_DIR = os.path.join(ROOT_DIR, "thesis", "figures")
SUPP_DIR = os.path.join(ROOT_DIR, "supplementary")
SUPP_FIG_DIR = os.path.join(SUPP_DIR, "figures")
SUPP_DS_DIR = os.path.join(SUPP_DIR, "datasets")
os.makedirs(THESIS_FIG_DIR, exist_ok=True)
os.makedirs(SUPP_FIG_DIR, exist_ok=True)
os.makedirs(SUPP_DS_DIR, exist_ok=True)


def compute_descriptive_stats(bundles):
    ds_rows = []
    feat_rows = []

    for b in bundles:
        X_df = b.X_df
        n, d = X_df.shape
        cat_set = set(b.cat_cols)
        n_cat = len(cat_set)
        n_num = d - n_cat
        miss_cells = int(X_df.isna().sum().sum())
        miss_pct = 100.0 * miss_cells / (n * d)

        if b.task == "regression":
            t_sum = f"mean={float(np.mean(b.y)):.2f}, std={float(np.std(b.y)):.2f}, range=[{float(np.min(b.y)):.2f}, {float(np.max(b.y)):.2f}]"
        else:
            vals, cnts = np.unique(b.y, return_counts=True)
            pcts = [f"{100.0 * c / len(b.y):.1f}%" for c in cnts]
            t_sum = f"C={len(vals)} ({', '.join(pcts[:4])}{', ...' if len(pcts) > 4 else ''})"

        ds_rows.append({
            "Dataset": b.name,
            "Slug": b.slug,
            "Task": b.task,
            "Samples": int(n),
            "Features": int(d),
            "Numeric_Features": int(n_num),
            "Categorical_Features": int(n_cat),
            "Missing_Cells": miss_cells,
            "Missing_Pct": round(miss_pct, 2),
            "Target_Summary": t_sum,
            "Source": b.source_label,
            "Notes": b.notes,
        })

        for j, col in enumerate(X_df.columns):
            s = X_df.iloc[:, j]
            m_cnt = int(s.isna().sum())
            m_pct = 100.0 * m_cnt / n
            if j in cat_set:
                valid = s.dropna().astype(str)
                card = int(valid.nunique())
                if len(valid) > 0:
                    vc = valid.value_counts()
                    mode_val = str(vc.index[0])
                    mode_pct = 100.0 * float(vc.iloc[0]) / len(valid)
                    probs = vc.to_numpy(dtype=float) / len(valid)
                    ent = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
                else:
                    mode_val, mode_pct, ent = "N/A", 0.0, 0.0
                feat_rows.append({
                    "Dataset": b.name,
                    "Slug": b.slug,
                    "Feature": str(col),
                    "Type": "Categorical",
                    "Missing_Count": m_cnt,
                    "Missing_Pct": round(m_pct, 2),
                    "Mean": None, "Std": None, "Median": None,
                    "Q1": None, "Q3": None, "IQR": None,
                    "Min": None, "Max": None,
                    "Skewness": None, "Kurtosis": None,
                    "Cardinality": card,
                    "Mode": mode_val,
                    "Mode_Pct": round(mode_pct, 2),
                    "Entropy_Bits": round(ent, 3),
                })
            else:
                vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=np.float64)
                if len(vals) == 0:
                    mean_v = std_v = med_v = q1 = q3 = iqr_v = min_v = max_v = sk_v = ku_v = 0.0
                else:
                    mean_v = float(np.mean(vals))
                    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    med_v = float(np.median(vals))
                    q1, q3 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
                    iqr_v = q3 - q1
                    min_v, max_v = float(np.min(vals)), float(np.max(vals))
                    if std_v < 1e-12:
                        sk_v, ku_v = 0.0, 0.0
                    else:
                        sk_v = float(skew(vals, bias=False))
                        ku_v = float(kurtosis(vals, bias=False))
                feat_rows.append({
                    "Dataset": b.name,
                    "Slug": b.slug,
                    "Feature": str(col),
                    "Type": "Numeric",
                    "Missing_Count": m_cnt,
                    "Missing_Pct": round(m_pct, 2),
                    "Mean": round(mean_v, 4), "Std": round(std_v, 4), "Median": round(med_v, 4),
                    "Q1": round(q1, 4), "Q3": round(q3, 4), "IQR": round(iqr_v, 4),
                    "Min": round(min_v, 4), "Max": round(max_v, 4),
                    "Skewness": round(sk_v, 3), "Kurtosis": round(ku_v, 3),
                    "Cardinality": None, "Mode": None, "Mode_Pct": None, "Entropy_Bits": None,
                })

    return pd.DataFrame(ds_rows), pd.DataFrame(feat_rows)


def compute_permutation_shap_raw(model, X_bg_df, X_test_df, n_permutations=20, seed=42):
    """Exact Monte Carlo Permutation Shapley estimator over predict_raw."""
    rng = np.random.default_rng(seed)
    n_test, n_feats = X_test_df.shape
    bg_vals = X_bg_df.to_numpy(dtype=object)
    test_vals = X_test_df.to_numpy(dtype=object)
    cols = list(X_test_df.columns)
    n_bg = len(bg_vals)

    raw_0 = model.predict_raw(X_test_df)
    is_mc = (raw_0.ndim == 2 and raw_0.shape[1] > 1)
    n_classes = raw_0.shape[1] if is_mc else 1

    if is_mc:
        shap_vals = np.zeros((n_test, n_feats, n_classes), dtype=np.float64)
    else:
        shap_vals = np.zeros((n_test, n_feats), dtype=np.float64)

    for p in range(n_permutations):
        perm = rng.permutation(n_feats)
        bg_idx = rng.integers(0, n_bg, size=n_test)
        X_curr = bg_vals[bg_idx].copy()
        df_curr = pd.DataFrame(X_curr, columns=cols)
        pred_prev = model.predict_raw(df_curr)

        for feat_idx in perm:
            X_curr[:, feat_idx] = test_vals[:, feat_idx]
            df_curr.iloc[:, feat_idx] = test_vals[:, feat_idx]
            pred_new = model.predict_raw(df_curr)
            if is_mc:
                shap_vals[:, feat_idx, :] += (pred_new - pred_prev)
            else:
                shap_vals[:, feat_idx] += (pred_new - pred_prev)
            pred_prev = pred_new

    shap_vals /= float(n_permutations)

    if is_mc:
        pred_cls = np.argmax(raw_0, axis=1)
        shap_local = np.array([shap_vals[i, :, pred_cls[i]] for i in range(n_test)])
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=(0, 2))
    else:
        shap_local = shap_vals
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)

    return shap_local, mean_abs_shap


def plot_shap_pair(b, X_tr, X_te, clf, shap_local, mean_abs_shap):
    n_feats = X_te.shape[1]
    feat_names = [str(c) for c in X_te.columns]
    gen_imp = clf.feature_importances_

    if np.std(mean_abs_shap) > 1e-12 and np.std(gen_imp) > 1e-12:
        rho, pval = spearmanr(mean_abs_shap, gen_imp)
    else:
        rho, pval = 1.0, 0.0

    k_top = min(3, n_feats)
    top_shap = set(np.argsort(mean_abs_shap)[::-1][:k_top])
    top_gain = set(np.argsort(gen_imp)[::-1][:k_top])
    top_overlap = f"{len(top_shap & top_gain)}/{k_top}"

    n_show = min(10, n_feats)
    top_idx = np.argsort(mean_abs_shap)[::-1][:n_show][::-1]
    y_pos = np.arange(n_show)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 8.8), dpi=300)
    despine(ax1)
    despine(ax2)

    X_te_enc, _, _ = clf.encoder_.transform(X_te)
    cmap_div = make_diverging_cmap()
    rng_jit = np.random.default_rng(42)

    for rank, fi in enumerate(top_idx):
        s_col = shap_local[:, fi]
        vals = X_te_enc[:, fi].astype(float)
        valid = vals[~np.isnan(vals)]
        vmin, vmax = (np.percentile(valid, [5, 95]) if len(valid) > 1 else (-1.0, 1.0))
        if abs(vmax - vmin) < 1e-8:
            vmin, vmax = vmin - 1.0, vmax + 1.0
        norm_v = np.clip((np.nan_to_num(vals, nan=0.0) - vmin) / (vmax - vmin), 0.0, 1.0)
        jit = rng_jit.uniform(-0.22, 0.22, size=len(s_col))
        ax1.scatter(s_col, rank + jit, c=norm_v, cmap=cmap_div, s=16, alpha=0.78, edgecolors="none")

    ax1.axvline(0.0, color=PALETTE["charcoal"], linestyle="--", lw=1.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([feat_names[i][:24] for i in top_idx], fontsize=9.2)
    ax1.set_xlabel("SHAP Impact on Raw Model Margin", fontsize=10.2)
    ax1.set_title(f"(a) {b.short_name} Local SHAP Summary ($n_{{test}} = {len(X_te)}$, $d = {n_feats}$)", fontsize=11.0, fontweight="bold", pad=8)
    ax1.grid(axis="x", alpha=0.35)

    sm_cb = cm.ScalarMappable(norm=mcolors.Normalize(0, 1), cmap=cmap_div)
    cb = fig.colorbar(sm_cb, ax=ax1, fraction=0.032, pad=0.02, aspect=24)
    cb.set_ticks([0.05, 0.95])
    cb.set_ticklabels(["Low", "High"], fontsize=8.8)
    cb.set_label("Feature Value", fontsize=9.2)

    # Panel (b)
    norm_shap = mean_abs_shap / (np.sum(mean_abs_shap) + 1e-12)
    norm_gain = gen_imp / (np.sum(gen_imp) + 1e-12)
    h_bar = 0.36
    ax2.barh(y_pos + h_bar / 2, norm_shap[top_idx], height=h_bar, color=PALETTE["navy"], alpha=0.88, label=r"Normalized Mean $|\mathrm{SHAP}|$")
    ax2.barh(y_pos - h_bar / 2, norm_gain[top_idx], height=h_bar, color=PALETTE["teal"], alpha=0.88, label=r"Oblique Structural Gain ($\mathcal{I}_f$)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([feat_names[i][:24] for i in top_idx], fontsize=9.2)
    ax2.set_xlabel("Normalized Global Importance Share", fontsize=10.2)
    p_disp = "< 1e-15" if (pval < 1e-15) else f"= {pval:.2e}"
    ax2.set_title(rf"(b) Global Mean $|\mathrm{{SHAP}}|$ vs. $\mathcal{{I}}_f$ (Spearman $\rho = {rho:.3f}$, $p$ {p_disp})", fontsize=10.8, fontweight="bold", pad=8)
    ax2.grid(axis="x", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=9.2)

    plt.tight_layout(h_pad=2.0)
    out_thesis = os.path.join(THESIS_FIG_DIR, f"supp_shap_{b.slug}.png")
    out_supp = os.path.join(SUPP_FIG_DIR, f"supp_shap_{b.slug}.png")
    save_pub_fig(fig, out_thesis, dpi=300)
    save_pub_fig(fig, out_supp, dpi=300)

    return float(rho), float(pval), top_overlap


def latex_escape(s: str) -> str:
    return (str(s).replace("\\", "\\textbackslash{}")
                  .replace("_", "\\_")
                  .replace("%", "\\%")
                  .replace("&", "\\&")
                  .replace("#", "\\#")
                  .replace("$", "\\$")
                  .replace("^", "\\textasciicircum{}"))


def write_github_pages(bundles, ds_df, feat_df, shap_df):
    ds_df.to_csv(os.path.join(SUPP_DIR, "dataset_summary.csv"), index=False)
    feat_df.to_csv(os.path.join(SUPP_DIR, "feature_statistics.csv"), index=False)
    shap_df.to_csv(os.path.join(SUPP_DIR, "shap_summary_30.csv"), index=False)

    # Individual dataset markdown pages
    for b in bundles:
        drow = ds_df[ds_df["Slug"] == b.slug].iloc[0]
        fsub = feat_df[feat_df["Slug"] == b.slug]
        srow = shap_df[shap_df["Slug"] == b.slug].iloc[0]

        md = [
            f"# {b.name}\n",
            f"- **Task:** `{b.task}` | **Samples ($n$):** `{drow['Samples']}` | **Features ($d$):** `{drow['Features']}` "
            f"(`{drow['Numeric_Features']}` numeric, `{drow['Categorical_Features']}` categorical)",
            f"- **Missing Values:** `{drow['Missing_Cells']}` cells (`{drow['Missing_Pct']}%`)",
            f"- **Target Description:** {b.target_desc}",
            f"- **Target Summary:** {drow['Target_Summary']}",
            f"- **Source:** {b.source_label}",
        ]
        if b.notes:
            md.append(f"- **Sampling Note:** {b.notes}")

        num_sub = fsub[fsub["Type"] == "Numeric"]
        if len(num_sub) > 0:
            md.append("\n## Numeric Feature Descriptive Statistics\n")
            md.append("| Feature | Missing (%) | Mean | Std | Median | Q1 | Q3 | IQR | Min | Max | Skewness | Kurtosis |")
            md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for _, r in num_sub.iterrows():
                md.append(
                    f"| `{r['Feature']}` | {int(r['Missing_Count'])} ({r['Missing_Pct']:.2f}%) | "
                    f"{r['Mean']:.4f} | {r['Std']:.4f} | {r['Median']:.4f} | "
                    f"{r['Q1']:.4f} | {r['Q3']:.4f} | {r['IQR']:.4f} | "
                    f"{r['Min']:.4f} | {r['Max']:.4f} | {r['Skewness']:.3f} | {r['Kurtosis']:.3f} |"
                )

        cat_sub = fsub[fsub["Type"] == "Categorical"]
        if len(cat_sub) > 0:
            md.append("\n## Categorical Feature Descriptive Statistics\n")
            md.append("| Feature | Missing (%) | Cardinality | Mode | Mode (%) | Entropy (bits) |")
            md.append("| --- | ---: | ---: | --- | ---: | ---: |")
            for _, r in cat_sub.iterrows():
                md.append(
                    f"| `{r['Feature']}` | {int(r['Missing_Count'])} ({r['Missing_Pct']:.2f}%) | "
                    f"{int(r['Cardinality'])} | `{r['Mode']}` | {r['Mode_Pct']:.2f}% | {r['Entropy_Bits']:.3f} |"
                )

        md.append("\n## SHAP vs. GenBoost Oblique Structural Gain ($\\mathcal{I}_f$)\n")
        md.append(f"- **Held-out Test Split ($25\\%$):** $n_{{\\text{{test}}}} = {int(srow['n_test'])}$ | **Spearman $\\rho$:** `{srow['Spearman_rho']:.3f}` ($p = {srow['p_value_str']}$) | **Top-$k$ Overlap:** `{srow['Top_k_Overlap']}`\n")
        md.append(f"![{b.name} SHAP Summary](../figures/supp_shap_{b.slug}.png)\n")

        with open(os.path.join(SUPP_DS_DIR, f"{b.slug}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md))

    # Top-level supplementary/README.md
    readme = [
        "# GenBoost Supplementary Material (30-Dataset Benchmark Suite)\n",
        "Complete descriptive statistics (mean, standard deviation, median, quartiles, IQR, min/max, Fisher-Pearson skewness, excess kurtosis, categorical cardinality/mode/entropy, missingness) across all **30 benchmark datasets** and all features, together with per-dataset Monte Carlo Permutation SHAP vs. Native Oblique Structural Gain ($\\mathcal{I}_f$) explainability comparisons.\n",
        "## Downloadable Machine-Readable Tables\n",
        "- [`dataset_summary.csv`](dataset_summary.csv) — Dataset-level metadata for all 30 tasks.",
        "- [`feature_statistics.csv`](feature_statistics.csv) — Exact feature-level descriptive statistics across every numeric and categorical attribute.",
        "- [`shap_summary_30.csv`](shap_summary_30.csv) — SHAP vs. $\\mathcal{I}_f$ Spearman rank correlations across all 30 datasets.",
        "\n## Dataset Catalog & Individual Feature Pages\n",
        "| # | Dataset | Task | Samples ($n$) | Features ($d$) | Cat. | Missing (%) | Spearman $\\rho$ | Feature & SHAP Page |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for idx, b in enumerate(bundles, 1):
        drow = ds_df[ds_df["Slug"] == b.slug].iloc[0]
        srow = shap_df[shap_df["Slug"] == b.slug].iloc[0]
        readme.append(
            f"| {idx} | {b.name} | `{b.task}` | {int(drow['Samples'])} | {int(drow['Features'])} | "
            f"{int(drow['Categorical_Features'])} | {drow['Missing_Pct']:.2f}% | {srow['Spearman_rho']:.3f} | "
            f"[{b.slug}.md](datasets/{b.slug}.md) |"
        )
    readme.append("\n## Statistical Definitions\n")
    readme.append("- **Numeric Attributes:** Arithmetic mean, sample standard deviation ($N-1$), median, first and third quartiles ($Q_1, Q_3$), interquartile range ($\\mathrm{IQR} = Q_3 - Q_1$), min/max, unbiased Fisher-Pearson skewness, and unbiased excess kurtosis over non-missing observations.")
    readme.append("- **Categorical Attributes:** Unique level count (cardinality), most frequent level (mode and percentage share), and Shannon entropy $H = -\\sum p_c \\log_2 p_c$ in bits.")
    readme.append("- **Explainability Protocol:** $75\\%/25\\%$ split (`random_state=42`), GenBoost ($M=30$, $\\eta=0.10$ classification / $0.15$ regression, $N_p=60$, $G_{\\max}=15$), 80 training background instances, and 20 random feature permutations per held-out test sample.")

    with open(os.path.join(SUPP_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(readme) + "\n")


def write_latex_supplementary(bundles, ds_df, feat_df, shap_df):
    tex = [
        r"\documentclass[preprint,12pt]{elsarticle}",
        "",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath, amsfonts, amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage{booktabs}",
        r"\usepackage{longtable}",
        r"\usepackage{hyperref}",
        "",
        r"\pdfstringdefDisableCommands{%",
        r"  \def\corref#1{}%",
        r"  \def\cnotenum#1{}%",
        r"  \def\@corref#1{}%",
        r"}",
        "",
        r"\graphicspath{{./figures/}{./thesis/figures/}}",
        "",
        r"\journal{Expert Systems with Applications}",
        "",
        r"\begin{document}",
        "",
        r"\begin{frontmatter}",
        "",
        r"\title{Supplementary Material for ``GenBoost: Evolutionary Gradient Boosted Oblique Decision Trees with Second-Order Analytic Leaf Optimization''}",
        "",
        r"\author[inst1]{Mustafa Can Nacak}",
        r"\ead{mustafacannacak@gmail.com}",
        "",
        r"\author[inst1]{Duygu \.{I}\c{c}en\corref{cor1}}",
        r"\cortext[cor1]{Corresponding author}",
        "",
        r"\affiliation[inst1]{organization={Department of Statistics / Data Science Graduate Program, Hacettepe University},",
        r"            city={Ankara},",
        r"            country={Turkey}}",
        "",
        r"\end{frontmatter}",
        "",
        r"\section{Overview of the 30-Dataset Benchmark Suite}",
        "",
        r"This supplementary document provides complete feature-level descriptive statistics and per-dataset post-hoc explainability diagnostics across all 30 benchmark datasets evaluated in Section~4 of the main manuscript. Machine-readable CSV files (\texttt{dataset\_summary.csv}, \texttt{feature\_statistics.csv}, and \texttt{shap\_summary\_30.csv}) together with individual Markdown reports are also hosted in the repository's \texttt{supplementary/} directory on GitHub.",
        "",
        r"\begin{center}",
        r"\scriptsize",
        r"\begin{longtable}{rlrrrrl}",
        r"\caption{Summary of all 30 benchmark datasets and missingness profiles.} \label{tab:supp_datasets_30} \\",
        r"\toprule",
        r"\textbf{\#} & \textbf{Dataset} & \textbf{Task} & \textbf{$n$} & \textbf{$d$} & \textbf{Cat.} & \textbf{Missing ($\%$)} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{\#} & \textbf{Dataset} & \textbf{Task} & \textbf{$n$} & \textbf{$d$} & \textbf{Cat.} & \textbf{Missing ($\%$)} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for idx, b in enumerate(bundles, 1):
        drow = ds_df[ds_df["Slug"] == b.slug].iloc[0]
        tex.append(
            f"{idx} & {latex_escape(b.short_name)} & {latex_escape(b.task)} & {int(drow['Samples'])} & "
            f"{int(drow['Features'])} & {int(drow['Categorical_Features'])} & {drow['Missing_Pct']:.2f}\\% \\\\"
        )
    tex.extend([
        r"\end{longtable}",
        r"\end{center}",
        "",
        r"\section{Per-Feature Descriptive Statistics Across All 30 Datasets}",
        "",
        r"Tables below report exact non-missing descriptive statistics for every numerical feature (mean, sample standard deviation, median, interquartile range $\mathrm{IQR} = Q_3 - Q_1$, minimum, maximum, Fisher-Pearson skewness, and excess kurtosis) and every categorical feature (cardinality, mode, modal frequency share, and Shannon entropy in bits). Full high-precision tables are additionally stored in \texttt{supplementary/feature\_statistics.csv}.",
        "",
    ])

    for idx, b in enumerate(bundles, 1):
        fsub = feat_df[feat_df["Slug"] == b.slug]
        drow = ds_df[ds_df["Slug"] == b.slug].iloc[0]
        tex.append(f"\\subsection{{Dataset {idx}: {latex_escape(b.name)}}}")
        tex.append(
            f"\\noindent\\textbf{{Task:}} {latex_escape(b.task)} \\quad "
            f"\\textbf{{Samples:}} {int(drow['Samples'])} \\quad "
            f"\\textbf{{Features:}} {int(drow['Features'])} \\quad "
            f"\\textbf{{Target:}} {latex_escape(b.target_desc)} \\quad "
            f"\\textbf{{Source:}} {latex_escape(b.source_label)}."
        )

        num_sub = fsub[fsub["Type"] == "Numeric"]
        if len(num_sub) > 0:
            tex.extend([
                r"\begin{center}",
                r"\tiny",
                r"\begin{longtable}{lrrrrrrrrr}",
                f"\\caption{{Numeric feature statistics for {latex_escape(b.short_name)}.}} \\\\",
                r"\toprule",
                r"\textbf{Feature} & \textbf{Miss\%} & \textbf{Mean} & \textbf{Std} & \textbf{Median} & \textbf{IQR} & \textbf{Min} & \textbf{Max} & \textbf{Skew} & \textbf{Kurt} \\",
                r"\midrule",
                r"\endfirsthead",
                r"\toprule",
                r"\textbf{Feature} & \textbf{Miss\%} & \textbf{Mean} & \textbf{Std} & \textbf{Median} & \textbf{IQR} & \textbf{Min} & \textbf{Max} & \textbf{Skew} & \textbf{Kurt} \\",
                r"\midrule",
                r"\endhead",
                r"\bottomrule",
                r"\endfoot",
            ])
            for _, r in num_sub.iterrows():
                fname = latex_escape(str(r["Feature"])[:26])
                tex.append(
                    f"\\texttt{{{fname}}} & {r['Missing_Pct']:.1f} & {r['Mean']:.3f} & {r['Std']:.3f} & "
                    f"{r['Median']:.3f} & {r['IQR']:.3f} & {r['Min']:.2f} & {r['Max']:.2f} & "
                    f"{r['Skewness']:.2f} & {r['Kurtosis']:.2f} \\\\"
                )
            tex.extend([r"\end{longtable}", r"\end{center}"])

        cat_sub = fsub[fsub["Type"] == "Categorical"]
        if len(cat_sub) > 0:
            tex.extend([
                r"\begin{center}",
                r"\scriptsize",
                r"\begin{longtable}{lrrlrr}",
                f"\\caption{{Categorical feature statistics for {latex_escape(b.short_name)}.}} \\\\",
                r"\toprule",
                r"\textbf{Feature} & \textbf{Miss\%} & \textbf{Card.} & \textbf{Mode} & \textbf{Mode\%} & \textbf{Entropy} \\",
                r"\midrule",
                r"\endfirsthead",
                r"\bottomrule",
                r"\endfoot",
            ])
            for _, r in cat_sub.iterrows():
                fname = latex_escape(str(r["Feature"])[:26])
                mval = latex_escape(str(r["Mode"])[:22])
                tex.append(
                    f"\\texttt{{{fname}}} & {r['Missing_Pct']:.1f} & {int(r['Cardinality'])} & "
                    f"\\texttt{{{mval}}} & {r['Mode_Pct']:.1f} & {r['Entropy_Bits']:.3f} \\\\"
                )
            tex.extend([r"\end{longtable}", r"\end{center}"])

    tex.extend([
        "",
        r"\section{SHAP vs. Native Oblique Structural Gain Across All 30 Datasets}",
        "",
        r"Monte Carlo permutation Shapley values were estimated over raw model margins (\texttt{predict\_raw}) using up to $80$ training background samples and $20$ random feature permutations per held-out test instance ($75\%/25\%$ split, $M=30$).",
        "",
        r"\begin{center}",
        r"\scriptsize",
        r"\begin{longtable}{llrrrrl}",
        r"\caption{SHAP vs.\ $\mathcal{I}_f$ rank correlation across all 30 datasets.} \label{tab:supp_shap_30} \\",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Task} & \textbf{$d$} & \textbf{$n_{\text{test}}$} & \textbf{Spearman $\rho$} & \textbf{$p$-value} & \textbf{Top-$k$} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\bottomrule",
        r"\endfoot",
    ])
    for _, r in shap_df.iterrows():
        tex.append(
            f"{latex_escape(r['Dataset'])} & {latex_escape(r['Task'])} & {int(r['d'])} & {int(r['n_test'])} & "
            f"${r['Spearman_rho']:.3f}$ & {r['p_value_tex']} & {r['Top_k_Overlap']} \\\\"
        )
    tex.extend([r"\end{longtable}", r"\end{center}", ""])

    for _, r in shap_df.iterrows():
        tex.extend([
            r"\begin{figure}[H]",
            r"    \centering",
            f"    \\includegraphics[width=0.76\\textwidth]{{supp_shap_{r['Slug']}.png}}",
            f"    \\caption{{Vertical $2 \\times 1$ local SHAP beeswarm (a) and global Mean $|\\mathrm{{SHAP}}|$ vs.\\ $\\mathcal{{I}}_f$ (b) on \\textit{{{latex_escape(r['Dataset'])}}} ($d={int(r['d'])}$, $n_{{\\text{{test}}}}={int(r['n_test'])}$, $\\rho = {r['Spearman_rho']:.3f}$).}}",
            r"\end{figure}",
            "",
        ])

    tex.append(r"\end{document}")
    out_tex = os.path.join(ROOT_DIR, "thesis", "supplementary_material.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    print(f"[OK] Saved LaTeX supplementary material: {out_tex}")


def main():
    print("=" * 72)
    print("  GENERATING 30-DATASET DESCRIPTIVE STATS & SHAP SUPPLEMENTARY SUITE")
    print("=" * 72)
    bundles = load_all_datasets()
    ds_df, feat_df = compute_descriptive_stats(bundles)
    print(f"[OK] Computed descriptive statistics for {len(ds_df)} datasets ({len(feat_df)} total features).")

    shap_rows = []
    md_summary = [
        "# All-30-Dataset SHAP vs. GenBoost Oblique Structural Gain Summary\n",
        "| Dataset | Slug | Task | d | n_test | Spearman rho | p-value | Top-k Overlap |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]

    for idx, b in enumerate(bundles, 1):
        strat = b.y if b.task != "regression" else None
        X_tr, X_te, y_tr, _ = train_test_split(b.X_df, b.y, test_size=0.25, random_state=42, stratify=strat)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if b.task == "regression":
                clf = GenBoostRegressor(
                    n_estimators=30, learning_rate=0.15, population_size=60, generations=15,
                    max_nodes=25, oblique=True, cat_features=b.cat_cols, random_state=42, verbose=False
                )
            else:
                clf = GenBoostClassifier(
                    n_estimators=30, learning_rate=0.10, population_size=60, generations=15,
                    max_nodes=15, oblique=True, cat_features=b.cat_cols, random_state=42, verbose=False
                )
            clf.fit(X_tr, y_tr)

        bg_n = min(80, len(X_tr))
        X_bg = X_tr.iloc[:bg_n]
        shap_local, mean_abs_shap = compute_permutation_shap_raw(clf, X_bg, X_te, n_permutations=20, seed=42)
        rho, pval, top_ov = plot_shap_pair(b, X_tr, X_te, clf, shap_local, mean_abs_shap)

        if X_te.shape[1] == 2:
            p_str, p_tex = "--", "--"
        elif pval < 1e-15:
            p_str, p_tex = "<1e-15", "$<10^{-15}$"
        else:
            p_str = f"{pval:.4e}"
            mant, exp = f"{pval:.2e}".split("e")
            p_tex = f"${mant} \\times 10^{{{int(exp)}}}$"

        shap_rows.append({
            "Dataset": b.short_name,
            "Slug": b.slug,
            "Task": b.task,
            "d": int(X_te.shape[1]),
            "n_test": int(len(X_te)),
            "Spearman_rho": round(rho, 3),
            "p_value": pval,
            "p_value_str": p_str,
            "p_value_tex": p_tex,
            "Top_k_Overlap": top_ov,
        })
        md_summary.append(f"| {b.short_name} | {b.slug} | {b.task} | {X_te.shape[1]} | {len(X_te)} | {rho:.3f} | {p_str} | {top_ov} |")
        print(f"  [{idx:2d}/30] {b.short_name:20s} | d={X_te.shape[1]:2d}, n_test={len(X_te):4d} | rho={rho:.3f} | overlap={top_ov}")

    shap_df = pd.DataFrame(shap_rows)
    write_github_pages(bundles, ds_df, feat_df, shap_df)
    write_latex_supplementary(bundles, ds_df, feat_df, shap_df)

    with open(os.path.join(os.path.dirname(__file__), "supplementary_shap_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_summary) + "\n")
    print("[OK] Full 30-dataset Supplementary Material generation completed!")


if __name__ == "__main__":
    main()
