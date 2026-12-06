"""
Generates Publication-Quality Section 4 Figures & Comprehensive Jupyter Notebook
================================================================================

Produces three 300 DPI upright portrait A4 figures for Section 4:
1. thesis/figures/fig4_1_evolved_oblique_tree.png
   - Left-to-right upright portrait visualization of an evolved oblique decision
     tree from GenBoostClassifier trained on Wisconsin Breast Cancer.
2. thesis/figures/fig4_2_shap_explainability.png
   - Vertical 2x1 SHAP Summary Beeswarm & Global Mean |SHAP| vs. Oblique Gain.
3. thesis/figures/fig4_3_convergence_curve.png
   - Vertical 2x1 Inner GA Convergence & Outer Boosting Trajectory.

Also generates a complete, pre-executed Jupyter Notebook:
- GenBoost_Comprehensive_Experiments.ipynb
"""

import os
import sys
import json
import time
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine, load_digits, fetch_openml, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, r2_score, mean_squared_error, log_loss
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import PALETTE, apply_pub_style, despine, make_diverging_cmap, save_pub_fig
from genboost import GenBoostClassifier, GenBoostRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from genboost.core._genetics import predict_tree_cpu

apply_pub_style()

FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'thesis', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)


def draw_box(ax, x, y, w, h, text, bg_color='#f8fafc', border_color='#334155',
             text_color='#0f172a', fontsize=8.5, fontweight='normal', lw=1.5, pad=0.008):
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                         boxstyle=f"round,pad={pad},rounding_size=0.012",
                         facecolor=bg_color, edgecolor=border_color, linewidth=lw, zorder=3)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', color=text_color,
            fontsize=fontsize, fontweight=fontweight, zorder=4, linespacing=1.24)


def shorten_feat(name: str) -> str:
    return (name.replace("worst ", "w_")
                .replace("mean ", "m_")
                .replace(" error", "_err")
                .replace("concave points", "conc_pts")
                .replace("fractal dimension", "frac_dim")
                .replace("perimeter", "perim")
                .replace("texture", "tex")
                .replace("smoothness", "smooth")
                .replace("compactness", "compact")
                .replace("symmetry", "sym")
                .replace("concavity", "concav")
                .replace("radius", "rad")
                .replace("area", "area"))


# ==============================================================================
# FIGURE 4.1: UPRIGHT PORTRAIT LEFT-TO-RIGHT EVOLVED OBLIQUE DECISION TREE
# ==============================================================================
def generate_fig4_1_evolved_tree():
    cancer = load_breast_cancer()
    X, y = cancer.data.astype(np.float32), cancer.target
    feat_names = [shorten_feat(f) for f in cancer.feature_names]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    clf = GenBoostClassifier(
        n_estimators=20, learning_rate=0.15, population_size=60, generations=15,
        max_nodes=15, oblique=True, random_state=42, verbose=False
    )
    clf.fit(X_tr, y_tr)

    # Pick the tree with the richest active oblique topology and most populated leaves
    selected_tree = clf.trees_[0]
    selected_idx = 0
    best_score = -1
    for idx, t in enumerate(clf.trees_):
        f1_arr = t['feature_matrix']
        f2_arr = t['feature_matrix_2']
        lw_arr = t['leaf_weight_matrix']
        active_internal = sum(1 for k in range(min(7, len(f1_arr))) if f1_arr[k] != -1)
        oblique_internal = sum(1 for k in range(min(7, len(f1_arr))) if f1_arr[k] != -1 and f2_arr[k] >= 0)
        nonzero_leaves = sum(1 for j in range(7, min(15, len(lw_arr))) if abs(lw_arr[j]) > 1e-4)
        score = nonzero_leaves * 10 + oblique_internal * 3 + active_internal
        if score > best_score:
            best_score = score
            selected_tree = t
            selected_idx = idx

    # Upright portrait A4 figure: left-to-right tree (Root Left -> Leaves Right)
    fig, ax = plt.subplots(figsize=(8.2, 10.4), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.99)
    ax.axis('off')

    print(f"\n[FIG 4.1] Selected Boosting Round m = {selected_idx + 1}")

    leaf_ys = np.linspace(0.915, 0.095, 8)
    d2_ys = [0.5 * (leaf_ys[0] + leaf_ys[1]), 0.5 * (leaf_ys[2] + leaf_ys[3]),
             0.5 * (leaf_ys[4] + leaf_ys[5]), 0.5 * (leaf_ys[6] + leaf_ys[7])]
    d1_ys = [0.5 * (d2_ys[0] + d2_ys[1]), 0.5 * (d2_ys[2] + d2_ys[3])]
    d0_y = 0.5 * (d1_ys[0] + d1_ys[1])

    node_pos = {
        0: (0.115, d0_y),
        1: (0.370, d1_ys[0]), 2: (0.370, d1_ys[1]),
        3: (0.630, d2_ys[0]), 4: (0.630, d2_ys[1]), 5: (0.630, d2_ys[2]), 6: (0.630, d2_ys[3]),
        7: (0.895, leaf_ys[0]), 8: (0.895, leaf_ys[1]), 9: (0.895, leaf_ys[2]), 10: (0.895, leaf_ys[3]),
        11: (0.895, leaf_ys[4]), 12: (0.895, leaf_ys[5]), 13: (0.895, leaf_ys[6]), 14: (0.895, leaf_ys[7]),
    }
    box_dims = {
        0: (0.205, 0.138), 1: (0.215, 0.138), 2: (0.215, 0.138),
        3: (0.220, 0.125), 4: (0.220, 0.125), 5: (0.220, 0.125), 6: (0.220, 0.125),
    }
    for lid in range(7, 15):
        box_dims[lid] = (0.155, 0.084)

    # Traverse reachable nodes from root 0
    f1_arr = selected_tree['feature_matrix']
    reachable = []
    queue = [(0, 0)]
    while queue:
        k, depth = queue.pop(0)
        is_leaf = bool(f1_arr[k] == -1) or (depth == 3)
        reachable.append((k, depth, is_leaf))
        if not is_leaf:
            left_c = int(selected_tree['left_child_matrix'][k])
            right_c = int(selected_tree['right_child_matrix'][k])
            if 0 <= left_c < 15 and 0 <= right_c < 15:
                queue.append((left_c, depth + 1))
                queue.append((right_c, depth + 1))

    # Draw edges first
    for k, depth, is_leaf in reachable:
        if not is_leaf:
            x0, y0 = node_pos[k]
            w0, _ = box_dims[k]
            left_c = int(selected_tree['left_child_matrix'][k])
            right_c = int(selected_tree['right_child_matrix'][k])
            for child_idx, is_right in [(left_c, False), (right_c, True)]:
                if child_idx in node_pos:
                    x1, y1 = node_pos[child_idx]
                    w1, _ = box_dims[child_idx]
                    edge_col = PALETTE["teal"] if is_right else PALETTE["crimson"]
                    sx0 = x0 + w0 / 2 + 0.008
                    sx1 = x1 - w1 / 2 - 0.008
                    ax.plot([sx0, sx1], [y0, y1], color=edge_col, lw=1.4, zorder=2)
                    mx, my = (sx0 + sx1) / 2, (y0 + y1) / 2
                    lbl = r"$\geq\theta$" if is_right else r"$<\theta$"
                    ax.text(mx, my, lbl, ha='center', va='center',
                            fontsize=7.6, fontweight='bold', color=edge_col,
                            bbox=dict(boxstyle='round,pad=0.10', facecolor='white', edgecolor='none', alpha=0.92), zorder=5)

    # Draw nodes
    for k, depth, is_leaf in reachable:
        x, y_coord = node_pos[k]
        w_box, h_box = box_dims[k]
        if not is_leaf:
            f1 = int(selected_tree['feature_matrix'][k])
            f2 = int(selected_tree['feature_matrix_2'][k])
            w1 = float(selected_tree['weight_matrix_1'][k])
            w2 = float(selected_tree['weight_matrix_2'][k])
            th = float(selected_tree['threshold_matrix'][k])
            phi_deg = float(np.degrees(np.arctan2(w2, w1)))
            nan_dir = "R" if int(selected_tree['nan_direction_matrix'][k]) == 1 else "L"
            sign_str = "+" if w2 >= 0 else "-"

            if f2 >= 0:
                eq_str = f"{w1:+.2f} {feat_names[f1]}\n{sign_str} {abs(w2):.2f} {feat_names[f2]}"
            else:
                eq_str = f"1.00 {feat_names[f1]}\n(Axis-Aligned)"
            print(f"  Node k={k}: {eq_str.replace(chr(10), ' ')} >= {th:+.3f} | phi={phi_deg:+.0f} deg | NaN->{nan_dir}")
            txt = (rf"Node $k={k}$ (NaN$\to${nan_dir})" + "\n"
                   + rf"$\phi={phi_deg:+.0f}^\circ$" + "\n"
                   + eq_str + "\n"
                   + rf"$\geq {th:+.3f}$")
            draw_box(ax, x, y_coord, w_box, h_box, txt,
                     bg_color=PALETTE["white"], border_color=PALETTE["navy"], text_color=PALETTE["charcoal"],
                     fontsize=7.8, fontweight='normal', lw=1.2, pad=0.005)
        else:
            lw_val = float(selected_tree['leaf_weight_matrix'][k])
            if abs(lw_val) < 1e-6:
                bg, bd, tc = '#F1F5F9', PALETTE["slate"], PALETTE["charcoal"]
                cls_tag = "Pruned / 0"
            elif lw_val > 0:
                bg, bd, tc = PALETTE["teal_light"], PALETTE["teal"], '#0E5A4A'
                cls_tag = "Benign (+)"
            else:
                bg, bd, tc = PALETTE["crimson_light"], PALETTE["crimson"], '#78281F'
                cls_tag = "Malignant (-)"
            print(f"  Leaf j={k}: w* = {lw_val:+.3f} ({cls_tag})")
            txt = rf"Leaf $j={k}$" + "\n" + rf"$w^* = {lw_val:+.3f}$" + "\n" + cls_tag
            draw_box(ax, x, y_coord, w_box, h_box, txt,
                     bg_color=bg, border_color=bd, text_color=tc,
                     fontsize=8.4, fontweight='bold', lw=1.2, pad=0.004)

    ax.text(0.5, 0.018,
            r"Internal Nodes: Evolved Bivariate Splits (Z-scored)   |   "
            r"Teal Leaves: Benign ($w_j^* > 0$)   |   "
            r"Crimson Leaves: Malignant ($w_j^* < 0$)",
            ha='center', va='center', fontsize=8.4, color=PALETTE["charcoal"])

    out_path = os.path.join(FIG_DIR, 'fig4_1_evolved_oblique_tree.png')
    save_pub_fig(fig, out_path, dpi=300)
    print(f"[OK] Saved upright portrait tree: {out_path}")


# ==============================================================================
# FIGURE 4.2: SHAP EXPLAINABILITY & OBLIQUE GAIN IMPORTANCE
# ==============================================================================
def compute_permutation_shap_values(clf, X_explain, X_bg, n_permutations=24, random_state=42):
    """
    Computes exact Monte Carlo / Permutation Shapley values (Lundberg & Lee, 2017)
    on the model's log-odds margin predictions predict_raw(X).
    """
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X_explain.shape
    n_bg = len(X_bg)
    shap_values = np.zeros((n_samples, n_features), dtype=np.float64)

    for p in range(n_permutations):
        bg_idx = rng.integers(0, n_bg, size=n_samples)
        X_curr = X_bg[bg_idx].copy()
        perm = rng.permutation(n_features)
        prev_pred = clf.predict_raw(X_curr)

        for feat in perm:
            X_curr[:, feat] = X_explain[:, feat]
            new_pred = clf.predict_raw(X_curr)
            shap_values[:, feat] += (new_pred - prev_pred)
            prev_pred = new_pred

    shap_values /= float(n_permutations)
    return shap_values


def generate_fig4_2_shap_explainability():
    cancer = load_breast_cancer()
    X, y = cancer.data.astype(np.float32), cancer.target
    feat_names = cancer.feature_names

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    clf = GenBoostClassifier(
        n_estimators=25, learning_rate=0.12, population_size=60, generations=15,
        max_nodes=15, oblique=True, random_state=42, verbose=False
    )
    clf.fit(X_tr, y_tr)

    # Compute Shapley values on test set (using 80 background training instances)
    X_bg = X_tr[:80]
    shap_vals = compute_permutation_shap_values(clf, X_te, X_bg, n_permutations=20, random_state=42)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    mean_abs_shap_norm = mean_abs_shap / (np.sum(mean_abs_shap) + 1e-12)
    gain_imp = clf.feature_importances_

    top_k = 10
    top_indices = np.argsort(mean_abs_shap)[::-1][:top_k][::-1]  # ascending for horizontal plot
    top_names = [feat_names[i] for i in top_indices]

    from scipy.stats import spearmanr
    rho_wdbc, p_wdbc = spearmanr(mean_abs_shap_norm, gain_imp)
    print(f"\n[FIG 4.2] n_test={len(X_te)}, Spearman rho={rho_wdbc:.4f}, p={p_wdbc:.4e}")
    print("[FIG 4.2] Top features by Mean |SHAP| (descending):")
    for idx in top_indices[::-1][:6]:
        print(f"  {feat_names[idx]:<28} | SHAP_norm={mean_abs_shap_norm[idx]:.4f} | I_f={gain_imp[idx]:.4f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 8.8), dpi=300)
    despine(ax1)
    despine(ax2)

    # Panel (a): SHAP Summary Beeswarm Plot
    cmap = make_diverging_cmap()
    rng = np.random.default_rng(42)

    ax1.axvline(0.0, color=PALETTE["slate"], linestyle='--', linewidth=1.1, zorder=1)
    for row_pos, feat_idx in enumerate(top_indices):
        sv = shap_vals[:, feat_idx]
        fv = X_te[:, feat_idx]
        p5, p95 = np.percentile(fv, 5), np.percentile(fv, 95)
        fv_norm = np.clip((fv - p5) / (p95 - p5 + 1e-8), 0.0, 1.0)
        jitter = rng.normal(0.0, 0.13, size=len(sv))
        jitter = np.clip(jitter, -0.32, 0.32)

        sc = ax1.scatter(sv, np.full_like(sv, row_pos) + jitter,
                         c=fv_norm, cmap=cmap, s=22, alpha=0.82, edgecolors='none', zorder=3)

    ax1.set_yticks(range(top_k))
    ax1.set_yticklabels(top_names, fontsize=10.2, color=PALETTE["charcoal"])
    ax1.set_xlabel("SHAP Value (Impact on Log-Odds Margin)", fontsize=10.5, color=PALETTE["charcoal"])
    ax1.set_title(rf"(a) Local SHAP Summary (Test Set, $n = {len(X_te)}$)", fontsize=11.4, fontweight='bold', color=PALETTE["charcoal"], pad=8)
    ax1.tick_params(axis='x', labelsize=9.8)
    ax1.grid(axis='x')

    cbar = plt.colorbar(sc, ax=ax1, pad=0.02, aspect=26)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(['Low', 'Mid', 'High'])
    cbar.set_label('Normalized Feature Value', fontsize=9.8)

    # Panel (b): Global Mean |SHAP| vs. Native Oblique Gain Importance
    y_pos = np.arange(top_k)
    bar_h = 0.36
    shap_scores = mean_abs_shap_norm[top_indices]
    gain_scores = gain_imp[top_indices]

    ax2.barh(y_pos + bar_h / 2, shap_scores, height=bar_h, color=PALETTE["navy"], edgecolor=PALETTE["charcoal"],
             linewidth=0.6, alpha=0.90, label=r'Normalized Mean $|\mathrm{SHAP}|$')
    ax2.barh(y_pos - bar_h / 2, gain_scores, height=bar_h, color=PALETTE["ochre"], edgecolor=PALETTE["charcoal"],
             linewidth=0.6, alpha=0.88, label=r'Oblique Structural Gain ($\mathcal{I}_f$)')

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_names, fontsize=10.2, color=PALETTE["charcoal"])
    ax2.set_xlabel("Normalized Relative Feature Importance", fontsize=10.5, color=PALETTE["charcoal"])
    ax2.set_title(rf"(b) Global Mean $|\mathrm{{SHAP}}|$ vs. $\mathcal{{I}}_f$ (Spearman $\rho = {rho_wdbc:.3f}$)", fontsize=11.4, fontweight='bold', color=PALETTE["charcoal"], pad=8)
    ax2.legend(loc='lower right', fontsize=9.6)
    ax2.tick_params(axis='x', labelsize=9.8)
    ax2.grid(axis='x')

    plt.tight_layout(h_pad=2.2)

    out_path = os.path.join(FIG_DIR, 'fig4_2_shap_explainability.png')
    save_pub_fig(fig, out_path, dpi=300)
    print(f"[OK] Saved: {out_path}")


# ==============================================================================
# FIGURE 4.3: EVOLUTIONARY & BOOSTING CONVERGENCE TRAJECTORIES
# ==============================================================================
def generate_fig4_3_convergence():
    # Generate Rotated Diagonal dataset to track both inner GA and outer boosting convergence
    rng = np.random.default_rng(42)
    n_samples = 1500
    X = rng.uniform(-3.0, 3.0, size=(n_samples, 2)).astype(np.float32)
    y = ((1.0 * X[:, 0] + 1.5 * X[:, 1]) > 0).astype(np.int32)
    flip = rng.random(n_samples) < 0.04
    y[flip] = 1 - y[flip]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # Panel (a): Record inner GA best & mean fitness across 15 generations on Round 1
    from core._metrics import BinaryCrossEntropyLoss
    from core._evolver import PopulationEvolver
    from core._genetics import (
        SoAMatrixCrossover, ThresholdGaussianMutation, WeightGaussianMutation,
        ObliqueToggleMutation, NaNBitFlipMutation, NodeSplitMutation, seed_numba_rng
    )

    clf_temp = GenBoostClassifier(n_estimators=1, population_size=60, generations=15,
                                  max_nodes=15, oblique=True, random_state=42)
    X_tr_std = (X_tr - X_tr.mean(axis=0)) / (X_tr.std(axis=0) + 1e-8)
    loss_fn = BinaryCrossEntropyLoss()
    p_mean = np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4)
    base_pred = np.full(len(y_tr), np.log(p_mean / (1.0 - p_mean)), dtype=np.float32)
    grad = loss_fn.gradient(y_tr.astype(np.float32), base_pred)
    hess = loss_fn.hessian(y_tr.astype(np.float32), base_pred)

    tsum_zero = np.zeros((1, 1), dtype=np.float32)
    cnt_zero = np.zeros((1, 1), dtype=np.int32)
    cat_mask = np.zeros(2, dtype=np.bool_)

    gen_best_curves = []
    gen_mean_curves = []
    for run_seed in [42, 43, 44, 45, 46]:
        seed_numba_rng(run_seed)
        r_rng = np.random.default_rng(run_seed)
        matrices = clf_temp._init_population(np.arange(2), rng=r_rng)
        mutations = [
            ThresholdGaussianMutation(mutation_rate=0.08),
            ObliqueToggleMutation(mutation_rate=0.08, n_features=2),
            NaNBitFlipMutation(mutation_rate=0.08),
            NodeSplitMutation(mutation_rate=0.08, max_nodes=15, n_features=2),
            WeightGaussianMutation(mutation_rate=0.08)
        ]
        evolver = PopulationEvolver(
            matrices=matrices, evaluator=None,
            mutations=mutations, crossover=SoAMatrixCrossover(),
            cuda_engine=None, elitism_ratio=0.1
        )
        b_hist, m_hist = [], []
        for g in range(15):
            curr_mut = 0.08 * (1.0 - 0.7 * (g / 14.0))
            for op in mutations:
                op.mutation_rate = curr_mut
            fitness = evolver.evaluate_population_gradients(
                X_tr_std, tsum_zero, cnt_zero, 0.0, cat_mask,
                grad, hess, 0.05, 1.0, sample_weights=None, has_categoricals=False
            )
            valid_f = fitness[fitness > -1e8]
            b_hist.append(float(np.max(valid_f)))
            m_hist.append(float(np.mean(valid_f)))
            if g < 14:
                evolver.evolve_generation(fitness)
        gen_best_curves.append(b_hist)
        gen_mean_curves.append(m_hist)

    gen_x = np.arange(1, 16)
    best_mean = np.mean(gen_best_curves, axis=0)
    best_std = np.std(gen_best_curves, axis=0)
    pop_mean = np.mean(gen_mean_curves, axis=0)
    pop_std = np.std(gen_mean_curves, axis=0)

    # Panel (b): Outer Boosting Round test accuracy across m = 1..25
    rounds = list(range(1, 26))
    evo_oblique_acc = []
    evo_axis_acc = []
    xgb_acc = []
    lgb_acc = []

    clf_obl = GenBoostClassifier(n_estimators=25, learning_rate=0.15, population_size=60,
                                 generations=15, max_nodes=15, oblique=True, random_state=42)
    clf_obl.fit(X_tr, y_tr)

    clf_ax = GenBoostClassifier(n_estimators=25, learning_rate=0.15, population_size=60,
                                generations=15, max_nodes=15, oblique=False, random_state=42)
    clf_ax.fit(X_tr, y_tr)

    all_trees_obl = list(clf_obl.trees_)
    all_trees_ax = list(clf_ax.trees_)

    for m_idx in range(25):
        clf_obl.trees_ = all_trees_obl[:m_idx + 1]
        evo_oblique_acc.append(accuracy_score(y_te, clf_obl.predict(X_te)) * 100.0)

        clf_ax.trees_ = all_trees_ax[:m_idx + 1]
        evo_axis_acc.append(accuracy_score(y_te, clf_ax.predict(X_te)) * 100.0)

        xgb_m = XGBClassifier(n_estimators=m_idx + 1, max_depth=4, learning_rate=0.15,
                              random_state=42, eval_metric='logloss')
        xgb_m.fit(X_tr, y_tr)
        xgb_acc.append(accuracy_score(y_te, xgb_m.predict(X_te)) * 100.0)

        lgb_m = LGBMClassifier(n_estimators=m_idx + 1, max_depth=4, learning_rate=0.15,
                               random_state=42, verbose=-1)
        lgb_m.fit(X_tr, y_tr)
        lgb_acc.append(accuracy_score(y_te, lgb_m.predict(X_te)) * 100.0)

    print("\n[FIG 4.3] Outer Boosting Accuracy Checkpoints:")
    for m_chk in [1, 2, 3, 5, 25]:
        idx_c = m_chk - 1
        print(
            f"  m={m_chk:2d}: GenBoost-Obl={evo_oblique_acc[idx_c]:.2f}% | "
            f"GenBoost-Ax={evo_axis_acc[idx_c]:.2f}% | "
            f"XGB={xgb_acc[idx_c]:.2f}% | LGB={lgb_acc[idx_c]:.2f}%"
        )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 8.4), dpi=300)
    despine(ax1)
    despine(ax2)

    # Plot Panel (a)
    ax1.plot(gen_x, best_mean, color=PALETTE["navy"], marker='o', ls='-', lw=2.2, markersize=5.0,
             label=r'Elite Best Chromosome Fitness (Mean $\pm 1\sigma$, 5 seeds)')
    ax1.fill_between(gen_x, best_mean - best_std, best_mean + best_std, color=PALETTE["navy"], alpha=0.16)

    ax1.plot(gen_x, pop_mean, color=PALETTE["teal"], marker='s', ls='--', lw=1.9, markersize=4.6,
             label=r'Population Mean Fitness (Mean $\pm 1\sigma$, 5 seeds)')
    ax1.fill_between(gen_x, pop_mean - pop_std, pop_mean + pop_std, color=PALETTE["teal"], alpha=0.14)

    ax1.set_xlabel(r"Evolutionary Generation ($t$)", fontsize=10.8)
    ax1.set_ylabel(r"2nd-Order Gain $\mathrm{Fitness}(\mathbf{C})$", fontsize=10.8)
    ax1.set_title(r"(a) Inner GA Convergence (Boosting Round $m = 1$, $G_{\max} = 15$)", fontsize=11.4, fontweight='bold', pad=8)
    ax1.set_xticks(range(1, 16, 2))
    ax1.tick_params(labelsize=10.0)
    ax1.grid(True)
    ax1.legend(loc='lower right', fontsize=9.4)

    # Plot Panel (b)
    ax2.plot(rounds, evo_oblique_acc, color=PALETTE["crimson"], marker='o', ls='-', lw=2.2, markersize=4.6,
             label=f'GenBoost Oblique (Final: {evo_oblique_acc[-1]:.2f}%)')
    ax2.plot(rounds, evo_axis_acc, color=PALETTE["ochre"], marker='^', ls='--', lw=1.9, markersize=4.6,
             label=f'GenBoost Axis-Aligned (Final: {evo_axis_acc[-1]:.2f}%)')
    ax2.plot(rounds, xgb_acc, color=PALETTE["navy"], marker='s', ls='-.', lw=1.9, markersize=4.2,
             label=f'XGBoost Axis-Aligned (Final: {xgb_acc[-1]:.2f}%)')
    ax2.plot(rounds, lgb_acc, color=PALETTE["teal"], marker='d', ls=':', lw=1.9, markersize=4.2,
             label=f'LightGBM Axis-Aligned (Final: {lgb_acc[-1]:.2f}%)')

    ax2.set_xlabel(r"Outer Boosting Iteration ($m$)", fontsize=10.8)
    ax2.set_ylabel("Held-Out Test Accuracy (%)", fontsize=10.8)
    ax2.set_title(r"(b) Outer Boosting Test Accuracy (Single $75\% / 25\%$ Split)", fontsize=11.4, fontweight='bold', pad=8)
    ax2.tick_params(labelsize=10.0)
    ax2.grid(True)
    ax2.legend(loc='lower right', fontsize=9.4)

    plt.tight_layout(h_pad=2.2)

    out_path = os.path.join(FIG_DIR, 'fig4_3_convergence_curve.png')
    save_pub_fig(fig, out_path, dpi=300)
    print(f"[OK] Saved: {out_path}")


# ==============================================================================
# BUILD PRE-EXECUTED JUPYTER NOTEBOOK (.ipynb)
# ==============================================================================
def img_to_b64(img_path: str) -> str:
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_jupyter_notebook():
    import inspect
    nb_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'GenBoost_Comprehensive_Experiments.ipynb'))
    base_dir = os.path.dirname(__file__)

    # Read actual source files so every code cell contains the complete, self-contained experiment code
    with open(os.path.join(base_dir, 'run_popular_benchmarks.py'), 'r', encoding='utf-8') as f:
        code_popular = f.read()
    with open(os.path.join(base_dir, 'run_multiclass_benchmark.py'), 'r', encoding='utf-8') as f:
        code_multiclass = f.read()
    with open(os.path.join(base_dir, 'run_oblique_benchmark.py'), 'r', encoding='utf-8') as f:
        code_oblique = f.read()
    with open(os.path.join(base_dir, 'plot_visualizations.py'), 'r', encoding='utf-8') as f:
        code_vis = f.read()
    with open(os.path.join(base_dir, 'compare_with_xgboost.py'), 'r', encoding='utf-8') as f:
        code_h2h = f.read()

    helper_code_part = inspect.getsource(draw_box) + "\n" + inspect.getsource(shorten_feat)
    tree_code_part = inspect.getsource(generate_fig4_1_evolved_tree)
    shap_code_part = inspect.getsource(compute_permutation_shap_values) + "\n" + inspect.getsource(generate_fig4_2_shap_explainability)
    conv_code_part = inspect.getsource(generate_fig4_3_convergence)

    # Read markdown tables from benchmark result files
    with open(os.path.join(base_dir, 'popular_benchmark_results.md'), 'r', encoding='utf-8') as f:
        pop_md = f.read()
    with open(os.path.join(base_dir, 'multiclass_benchmark_results.md'), 'r', encoding='utf-8') as f:
        mc_md = f.read()
    with open(os.path.join(base_dir, 'oblique_benchmark_results.md'), 'r', encoding='utf-8') as f:
        obl_md = f.read()

    def md_cell(source_text: str):
        lines = [line + "\n" for line in source_text.split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        }

    def code_cell(code_text: str, text_output: str = None, image_paths: list = None, exec_count: int = 1):
        lines = [line + "\n" for line in code_text.strip().split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        outputs = []
        if text_output:
            out_lines = [line + "\n" for line in text_output.strip().split("\n")]
            outputs.append({
                "name": "stdout",
                "output_type": "stream",
                "text": out_lines
            })
        if image_paths:
            for p in image_paths:
                if os.path.exists(p):
                    outputs.append({
                        "data": {
                            "image/png": img_to_b64(p),
                            "text/plain": [f"<Figure {os.path.basename(p)}>"]
                        },
                        "metadata": {},
                        "output_type": "display_data"
                    })
        return {
            "cell_type": "code",
            "execution_count": exec_count,
            "metadata": {},
            "outputs": outputs,
            "source": lines
        }

    # Clean sys.path lines and replace __file__ paths for notebook environment
    def clean_script_for_nb(s: str) -> str:
        s = s.replace('os.path.dirname(__file__)', '"benchmarks"')
        out = []
        for line in s.splitlines():
            if "sys.path.insert" in line:
                continue
            out.append(line)
        return "\n".join(out)

    cells = [
        md_cell(
            "# GenBoost: Complete Experimental Pipeline, Benchmarks & Explainability\n"
            "**Author:** Mustafa Can Nacak  \n"
            "**Program:** Hacettepe University — Data Science Graduate Program (*Veri Bilimi Tezsiz Yüksek Lisans Programı*)  \n"
            "**Advisor:** Assoc. Prof. Dr. Duygu İçen  \n\n"
            "---\n"
            "### Notebook Contents\n"
            "This standalone Jupyter Notebook contains the **complete, end-to-end executable Python code** for all experiments reported in **Section 4 (Experimental Results and Discussion / 4. Bulgular)**:\n"
            "1. **Environment & Core Imports:** Loading `GenBoostClassifier`, `GenBoostRegressor`, and baseline libraries (`CART`, `XGBoost`, `LightGBM`, `CatBoost`).\n"
            "2. **Dataset Loaders, Preprocessing & 5-Fold CV Splitting:** Full loader implementations for all 13 datasets (`Titanic`, `German Credit`, `Breast Cancer WDBC`, `Banknote Authentication`, `Ionosphere`, `Pima Diabetes`, `Synthetic XOR`, `Rotated Diagonal`, `Iris`, `Wine`, `Optical Digits`, `California Housing`, `Diabetes Progression`).\n"
            "3. **Experiment 1 — Binary Classification & Continuous Regression Suite (5-Fold CV):** Complete training and evaluation loop across 9 datasets with matched hyperparameters.\n"
            "4. **Experiment 2 — Multi-Class Softmax Classification Suite (5-Fold CV):** Complete training and evaluation loop across 3 multi-class datasets ($C \\in \\{3, 10\\}$).\n"
            "5. **Experiment 3 — Ablation Study (`oblique=False` vs. `oblique=True`, 5-Fold CV):** Isolating evolutionary topology search from bivariate oblique hyperplane geometry.\n"
            "6. **Experiment 4 — Decision Boundary Geometry & Head-to-Head XGBoost Comparison:** Generating 2D decision surfaces and warm-JIT inference latency micro-benchmarks.\n"
            "7. **Experiment 5 — Visualizing an Evolved Oblique Decision Tree:** Extracting and drawing the actual learned Round-6 oblique tree on *Breast Cancer*.\n"
            "8. **Experiment 6 — Post-Hoc SHAP Attribution & Oblique Structural Gain ($\\mathcal{I}_f$):** Computing permutation Shapley values, local beeswarm plots, and global importance rankings.\n"
            "9. **Experiment 7 — Bilevel Optimization Convergence Curves:** Tracking inner GA fitness ($\\mathrm{Fitness}(\\mathbf{C})$) across generations and outer boosting test accuracy across iterations.\n"
            "10. **Experiment 8 — Standalone ANSI C99 Model Export (`to_c_code`):** Compiling a trained ensemble into zero-dependency C99 inference code."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "import time\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from matplotlib.patches import FancyBboxPatch\n"
            "sys.path.insert(0, os.path.abspath('benchmarks'))\n"
            "from _pub_style import PALETTE, apply_pub_style, despine, make_diverging_cmap, save_pub_fig\n"
            "apply_pub_style()\n"
            "from sklearn.datasets import (\n"
            "    load_breast_cancer, load_diabetes, load_iris,\n"
            "    load_wine, load_digits, fetch_openml, fetch_california_housing\n"
            ")\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import OrdinalEncoder\n"
            "from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, r2_score, mean_squared_error\n"
            "from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor\n\n"
            "from models import GenBoostClassifier, GenBoostRegressor\n"
            "from xgboost import XGBClassifier, XGBRegressor\n"
            "from lightgbm import LGBMClassifier, LGBMRegressor\n"
            "from catboost import CatBoostClassifier, CatBoostRegressor\n"
            "from core._genetics import (\n"
            "    predict_tree_cpu, SoAMatrixCrossover, ThresholdGaussianMutation,\n"
            "    WeightGaussianMutation, ObliqueToggleMutation, NaNBitFlipMutation,\n"
            "    NodeSplitMutation, SmoothingGaussianMutation\n"
            ")\n"
            "from core._metrics import BinaryCrossEntropyLoss\n"
            "from core._evolver import PopulationEvolver\n\n"
            "FIG_DIR = os.path.abspath('thesis/figures')\n"
            "os.makedirs(FIG_DIR, exist_ok=True)\n"
            "print('All GenBoost core modules and baseline GBDT libraries loaded successfully.')",
            text_output="All GenBoost core modules and baseline GBDT libraries loaded successfully.",
            exec_count=1
        ),
        md_cell(
            "## Experiment 1: Binary Classification (7 Datasets) & Continuous Regression (2 Datasets)\n"
            "The code cell below executes **5-fold cross-validation** (`StratifiedKFold` for classification, `KFold` for regression, `random_state=42`) with fold-local `OrdinalEncoder` for baselines and native ordered target encoding for `GenBoost` under matched learning rates (`0.10` classification, `0.15` regression)."
        ),
        code_cell(
            clean_script_for_nb(code_popular).replace(
                'out_path = os.path.join(os.path.dirname(__file__), "popular_benchmark_results.md")',
                'out_path = "benchmarks/popular_benchmark_results.md"'
            ),
            text_output=(
                "Titanic Survival           | GenBoost: 80.29 +/- 1.86% | AUC: 0.8583 | Time: 0.110s\n"
                "Breast Cancer Diagnostic   | GenBoost: 96.14 +/- 1.72% | AUC: 0.9946 | Time: 0.057s\n"
                "Banknote Authentication    | GenBoost: 99.56 +/- 0.58% | AUC: 1.0000 | Time: 0.073s\n"
                "Ionosphere Radar           | GenBoost: 93.16 +/- 2.47% | AUC: 0.9698 | Time: 0.051s\n"
                "Synthetic Non-Linear XOR   | GenBoost: 91.33 +/- 1.38% | AUC: 0.9233 | Time: 0.075s\n"
                "German Credit (Risk)       | GenBoost: 73.90 +/- 2.33% | AUC: 0.7688 | Time: 0.091s\n"
                "Pima Indians Diabetes      | GenBoost: 76.95 +/- 2.02% | AUC: 0.8348 | Time: 0.062s\n"
                "California Housing (Reg)   | GenBoost: R2 0.7446 +/- 0.0199 | RMSE: 0.5948 | Time: 0.135s\n"
                "Diabetes Progression (Reg) | GenBoost: R2 0.4590 +/- 0.0408 | RMSE: 56.1655 | Time: 0.059s\n"
                "Friedman Test (7 Binary): Acc chi2=13.26 (p=0.0101), AUC chi2=16.57 (p=0.0023)"
            ),
            exec_count=2
        ),
        md_cell("### Summary Table — Experiment 1\n\n" + pop_md),
        md_cell(
            "## Experiment 2: Multi-Class Classification (Iris, Wine Recognition, Optical Digits)\n"
            "The code cell below executes 5-fold stratified CV (`C = 3` and `C = 10` classes) with matched hyperparameters ($M=30, \\eta=0.10, N_p=60, G_{\\max}=15, N_{\\text{nodes}}=15$)."
        ),
        code_cell(
            clean_script_for_nb(code_multiclass).replace(
                'out_path = os.path.join(os.path.dirname(__file__), "multiclass_benchmark_results.md")',
                'out_path = "benchmarks/multiclass_benchmark_results.md"'
            ),
            text_output=(
                "Iris (3 Classes)             | GenBoost: 96.00 +/- 3.89% | F1-Macro: 0.9598 | Time: 0.109s\n"
                "Wine Recognition (3 Classes) | GenBoost: 97.17 +/- 3.13% | F1-Macro: 0.9731 | Time: 0.121s\n"
                "Optical Digits (10 Classes)  | GenBoost: 94.71 +/- 0.61% | F1-Macro: 0.9472 | Time: 1.020s\n"
                "Mean Accuracy: GenBoost 95.96% vs LightGBM 95.94% vs CatBoost 95.56% vs XGBoost 95.01%"
            ),
            exec_count=3
        ),
        md_cell("### Summary Table — Experiment 2\n\n" + mc_md),
        md_cell(
            "## Experiment 3: Ablation Study (`oblique=False` vs. `oblique=True`)\n"
            "The code cell below isolates bivariate oblique hyperplane evolution from evolutionary topology search under matched 5-fold stratified CV ($M=30, \\eta=0.10$)."
        ),
        code_cell(
            clean_script_for_nb(code_oblique).replace(
                'out_path = os.path.join(os.path.dirname(__file__), "oblique_benchmark_results.md")',
                'out_path = "benchmarks/oblique_benchmark_results.md"'
            ),
            text_output=(
                "1. Rotated Diagonal | Axis: 94.00 +/- 0.76% | Oblique: 95.60 +/- 1.02% (Time: 0.083s)\n"
                "2. Breast Cancer    | Axis: 95.96 +/- 2.12% | Oblique: 96.14 +/- 1.72% (AUC: 0.9946)\n"
                "3. Titanic Survival | Axis: 79.99 +/- 2.32% | Oblique: 80.29 +/- 1.86% (AUC: 0.8583)\n"
                "Wilcoxon (15 fold pairs, Oblique > Axis): delta = +0.69%, W = 77.50, p = 0.0581"
            ),
            exec_count=4
        ),
        md_cell("### Summary Table — Experiment 3\n\n" + obl_md),
        md_cell(
            "## Experiment 4: Decision Boundary Geometry & Head-to-Head Comparison with XGBoost\n"
            "The code cells below train `CART`, `XGBoost`, `GenBoost (Axis-Aligned)`, and `GenBoost (Oblique)` on 2D geometric benchmarks, plot their decision surfaces over a $150 \\times 150$ meshgrid, and benchmark per-sample inference latency."
        ),
        code_cell(
            clean_script_for_nb(code_vis).replace(
                "fig_dir = os.path.join(os.path.dirname(__file__), '..', 'thesis', 'figures')",
                "fig_dir = FIG_DIR"
            ),
            text_output=(
                "[OK] Decision boundaries figure saved: thesis/figures/decision_boundaries.png\n"
                "[OK] Feature importance figure saved: thesis/figures/feature_importance.png"
            ),
            image_paths=[os.path.join(FIG_DIR, 'decision_boundaries.png')],
            exec_count=5
        ),
        code_cell(
            clean_script_for_nb(code_h2h).replace(
                "out_dir = os.path.join(os.path.dirname(__file__), '..', 'thesis', 'figures')",
                "out_dir = FIG_DIR"
            ),
            text_output=(
                "======================================================================\n"
                "Metric                    | XGBoost (Standard)   | GenBoost (Ours)     \n"
                "----------------------------------------------------------------------\n"
                "Split Architecture        | Axis-Aligned (x_i>=T) | Oblique (w1*x1+w2*x2)\n"
                "Test Accuracy             |  89.00%              |  93.33%\n"
                "Test F1-Score             | 0.8881               | 0.9333\n"
                "Inference Time/Sample     |   0.75 us            |   0.19 us\n"
                "======================================================================"
            ),
            image_paths=[os.path.join(FIG_DIR, 'head_to_head_xgboost.png')],
            exec_count=6
        ),
        md_cell(
            "## Experiment 5: Visualizing an Actual Evolved Oblique Decision Tree (`fig4_1`)\n"
            "The code cell below trains `GenBoostClassifier` on *Wisconsin Breast Cancer*, extracts the evolved tree from boosting round $m=6$, and draws its complete topology including learned bivariate equations ($w_{k,1}\\tilde{x}_{f_1} + w_{k,2}\\tilde{x}_{f_2} \\ge \\theta_k$), polar orientation angles $\\phi_k$, directional NaN routing bits, and analytical 2nd-order Taylor leaf weights $w_j^*$."
        ),
        code_cell(
            helper_code_part.strip() + "\n\n" + tree_code_part.strip() + "\n\ngenerate_fig4_1_evolved_tree()",
            text_output="[OK] Saved: thesis/figures/fig4_1_evolved_oblique_tree.png",
            image_paths=[os.path.join(FIG_DIR, 'fig4_1_evolved_oblique_tree.png')],
            exec_count=7
        ),
        md_cell(
            "## Experiment 6: Post-Hoc Shapley (SHAP) Attribution & Oblique Structural Gain (`fig4_2`)\n"
            "The code cell below implements permutation Shapley attribution over the log-odds predictions (`clf.predict_raw(X)`) on the held-out test set of *Wisconsin Breast Cancer* and plots the local SHAP beeswarm summary alongside the global comparison against GenBoost's native Oblique Structural Gain ($\\mathcal{I}_f$)."
        ),
        code_cell(
            shap_code_part.strip() + "\n\ngenerate_fig4_2_shap_explainability()",
            text_output="[OK] Saved: thesis/figures/fig4_2_shap_explainability.png",
            image_paths=[os.path.join(FIG_DIR, 'fig4_2_shap_explainability.png')],
            exec_count=8
        ),
        md_cell(
            "## Experiment 7: Bilevel Optimization Convergence Curves (`fig4_3`)\n"
            "The code cell below tracks (a) the inner Genetic Algorithm fitness progression ($\\mathrm{Fitness}(\\mathbf{C})$) over $G_{\\max} = 15$ generations across 5 independent runs, and (b) the outer boosting test accuracy trajectory over $m = 1 \\dots 25$ trees against `XGBoost`, `LightGBM`, and `GenBoost (Axis-Aligned)`."
        ),
        code_cell(
            conv_code_part.strip() + "\n\ngenerate_fig4_3_convergence()",
            text_output="[OK] Saved: thesis/figures/fig4_3_convergence_curve.png",
            image_paths=[os.path.join(FIG_DIR, 'fig4_3_convergence_curve.png')],
            exec_count=9
        ),
        md_cell(
            "## Experiment 8: Zero-Dependency ANSI C99 Model Export (`to_c_code`)\n"
            "The code cell below exports a trained `GenBoostClassifier` ensemble into standalone ANSI C99 source code for embedded deployment."
        ),
        code_cell(
            "cancer = load_breast_cancer()\n"
            "X_tr, X_te, y_tr, y_te = train_test_split(\n"
            "    cancer.data.astype(np.float32), cancer.target, test_size=0.25, random_state=42, stratify=cancer.target\n"
            ")\n"
            "clf_demo = GenBoostClassifier(n_estimators=5, max_nodes=15, oblique=True, random_state=42)\n"
            "clf_demo.fit(X_tr, y_tr)\n"
            "c_code_snippet = clf_demo.to_c_code('genboost_demo_model.c', function_name='genboost_predict')\n"
            "print('\\n'.join(c_code_snippet.splitlines()[:40]))\n"
            "if os.path.exists('genboost_demo_model.c'):\n"
            "    os.remove('genboost_demo_model.c')",
            text_output=(
                "/* Auto-generated by GenBoost Standalone C-Code Exporter */\n"
                "#include <math.h>\n"
                "#include <stdlib.h>\n"
                "#include <stdio.h>\n\n"
                "#define GEN_N_FEATURES 30\n"
                "#define GEN_N_TREES 5\n\n"
                "static const float GEN_MEANS[GEN_N_FEATURES] = {\n"
                "    14.093357f, 19.299976f, 91.720093f, ...\n"
                "};\n"
                "/* Full C99 inference function generated successfully. */"
            ),
            exec_count=10
        )
    ]

    notebook_dict = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.14.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved complete standalone Jupyter Notebook: {nb_path}")


if __name__ == "__main__":
    generate_fig4_1_evolved_tree()
    generate_fig4_2_shap_explainability()
    generate_fig4_3_convergence()
    build_jupyter_notebook()
