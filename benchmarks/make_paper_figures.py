"""Draw the data figures of the paper from freshly fitted models.

Every line, point and number comes from a model fitted in this script; the
values quoted in the text are printed and written to ``figure_numbers.json``.

Usage: python benchmarks/make_paper_figures.py [--out paper/generated]
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pub_style import (
    BLUE,
    INK,
    MUTED,
    ORANGE,
    TEXT_WIDTH,
    apply_pub_style,
    panel_label,
    plot_decision_regions,
    plot_shap_summary,
    save_fig,
)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from evogbm import EvoGBMClassifier
from evogbm.core._evolver import PopulationEvolver

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def planar_data(rule, n, half_width, noise, seed=42):
    """Uniform points in a square, labelled by `rule`, with a share of flipped labels."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-half_width, half_width, size=(n, 2)).astype(np.float32)
    y = (rule(X[:, 0], X[:, 1]) > 0).astype(int)
    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]
    return X, y


def active_leaves(tree) -> int:
    """Number of leaves reachable from the root."""
    stack, leaves = [0], 0
    while stack:
        k = stack.pop()
        if tree["feature_matrix"][k] == -1:
            leaves += 1
        else:
            stack += [int(tree["left_child_matrix"][k]), int(tree["right_child_matrix"][k])]
    return leaves


def diagonal_bands():
    """Two diagonal bands, one learned oblique split and the smallest CART tree that matches it."""
    rng = np.random.RandomState(42)
    n = 120
    a0 = rng.uniform(-2.2, 1.2, n)
    b0 = -0.8 * a0 - 0.7 + rng.normal(0, 0.35, n)
    a1 = rng.uniform(-1.2, 2.2, n)
    b1 = -0.8 * a1 + 0.7 + rng.normal(0, 0.35, n)
    X = np.r_[np.c_[a0, b0], np.c_[a1, b1]].astype(np.float32)
    y = np.r_[np.zeros(n, int), np.ones(n, int)]

    stump = EvoGBMClassifier(n_estimators=1, max_nodes=3, population_size=60, generations=15, random_state=42)
    stump.fit(X, y)
    errors_oblique = int((stump.predict(X) != y).sum())
    tree = stump.trees_[0]
    for n_leaves in range(2, 2 * n):
        cart = DecisionTreeClassifier(max_leaf_nodes=n_leaves, random_state=42).fit(X, y)
        if (cart.predict(X) != y).sum() <= errors_oblique:
            break
    return X, y, stump, cart, {
        "n": 2 * n, "cart_leaves": int(cart.get_n_leaves()), "cart_depth": int(cart.get_depth()),
        "cart_errors": int((cart.predict(X) != y).sum()), "oblique_errors": errors_oblique,
        "angle_deg": float(np.degrees(np.arctan2(tree["weight_matrix_2"][0], tree["weight_matrix_1"][0]))),
        "threshold": float(tree["threshold_matrix"][0]),
        "features": [int(tree["feature_matrix"][0]), int(tree["feature_matrix_2"][0])],
    }


def figure_oblique_geometry(out):
    """One learned oblique split against the smallest CART tree that matches it."""
    X, y, stump, cart, numbers = diagonal_bands()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.55), sharex=True, sharey=True, layout="constrained")
    limits = ((-2.5, 2.5), (-2.5, 2.5))
    plot_decision_regions(axes[0], lambda g: cart.predict_proba(g)[:, 1], X, y, limits)
    plot_decision_regions(axes[1], lambda g: stump.predict_proba(g)[:, 1], X, y, limits)
    panel_label(axes[0], f"(a) CART, {cart.get_n_leaves()} leaves")
    panel_label(axes[1], "(b) one oblique split, 2 leaves")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    axes[0].legend(loc="lower left", handletextpad=0.1, borderaxespad=0.1, markerscale=1.5)
    save_fig(fig, os.path.join(out, "oblique_geometry.pdf"))
    return numbers


def figure_taylor(out):
    """Taylor expansion of the logistic loss and the L2-penalised leaf objective."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.3), layout="constrained")
    start = -0.5
    f = np.linspace(-1.8, 2.3, 300)
    p = 1.0 / (1.0 + np.exp(-start))
    g, h, loss0 = p - 1.0, p * (1.0 - p), np.log1p(np.exp(-start))
    ax1.plot(f, np.log1p(np.exp(-(start + f))), color=INK, label="logistic loss")
    ax1.plot(f, loss0 + g * f, color=MUTED, ls=":", label="first order")
    ax1.plot(f, loss0 + g * f + 0.5 * h * f ** 2, color=BLUE, ls="--", label="second order")
    ax1.plot(0, loss0, "o", color=INK, ms=3.5)
    ax1.set(xlim=(-1.8, 2.3), ylim=(0, 2.3), xlabel=r"step $f_m(\mathbf{x}_i)$", ylabel="loss")
    ax1.legend(loc="upper right")
    panel_label(ax1, "(a)")

    w = np.linspace(-0.4, 2.4, 300)
    for lam, color, end in ((0, BLUE, 2.38), (4, ORANGE, 2.18), (12, INK, 1.37)):
        objective = -12.0 * w + 0.5 * (8.0 + lam) * w ** 2
        best = 12.0 / (8.0 + lam)
        ax2.plot(w, objective, color=color)
        ax2.plot(best, -6.0 * best, "o", color=color, ms=3.5)
        ax2.annotate(rf"$\lambda={lam}$", (end, -12.0 * end + 0.5 * (8.0 + lam) * end ** 2),
                     xytext=(-3, 2), textcoords="offset points", ha="right", fontsize=7.5)
    ax2.axhline(0, color=MUTED, lw=0.5, zorder=0)
    ax2.set(xlim=(-0.4, 2.45), ylim=(-10, 4), xlabel="leaf weight $w_j$", ylabel="leaf objective")
    panel_label(ax2, "(b)")
    save_fig(fig, os.path.join(out, "taylor.pdf"))
    return {}


def figure_decision_boundaries(out):
    """Four models on two synthetic planes."""
    planes = {
        "rotated_diagonal": planar_data(lambda a, b: a + 1.5 * b, 600, 2.5, 0.05),
        "xor": planar_data(lambda a, b: a * b, 600, 2.5, 0.05),
    }
    evo = {"n_estimators": 25, "learning_rate": 0.15, "population_size": 50, "generations": 12,
           "max_nodes": 15, "random_state": 42}
    models = {
        "CART": lambda: DecisionTreeClassifier(max_depth=4, random_state=42),
        "XGBoost": lambda: XGBClassifier(n_estimators=25, max_depth=4, learning_rate=0.15, random_state=42,
                                         eval_metric="logloss"),
        "EvoGBM, axis-aligned": lambda: EvoGBMClassifier(oblique=False, **evo),
        "EvoGBM, oblique": lambda: EvoGBMClassifier(oblique=True, **evo),
    }
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.15), sharex=True, sharey=True, layout="constrained")
    numbers = {}
    for row, (plane, (X, y)) in enumerate(planes.items()):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        for col, (name, make) in enumerate(models.items()):
            ax = axes[row, col]
            model = make().fit(X_tr, y_tr)
            acc = 100.0 * accuracy_score(y_te, model.predict(X_te))
            numbers[f"{plane}/{name}"] = round(acc, 2)
            plot_decision_regions(ax, lambda g, m=model: m.predict_proba(g)[:, 1], X_te, y_te, ((-2.6, 2.6), (-2.6, 2.6)))
            ax.set_aspect("equal")
            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])
            ax.set_title(f"{name}\n{acc:.1f}%" if row == 0 else f"{acc:.1f}%", fontsize=7.5, pad=3)
    axes[0, 0].set_ylabel("rotated diagonal\n$x_2$")
    axes[1, 0].set_ylabel("XOR\n$x_2$")
    for ax in axes[1]:
        ax.set_xlabel("$x_1$")
    save_fig(fig, os.path.join(out, "decision_boundaries.pdf"))
    return numbers


def _round_one_fitness(X, y, seed, generations=15):
    """Best and mean fitness per generation of the first boosting round."""
    history = []
    original = PopulationEvolver.evaluate

    def recording(self, *args, **kwargs):
        fitness = original(self, *args, **kwargs)
        valid = fitness[fitness > -1e8]
        history.append((valid.max(), valid.mean()))
        return fitness

    PopulationEvolver.evaluate = recording
    try:
        EvoGBMClassifier(n_estimators=1, population_size=60, generations=generations, max_nodes=15,
                         random_state=seed).fit(X, y)
    finally:
        PopulationEvolver.evaluate = original
    return np.array(history)


def figure_convergence(out):
    """Fitness inside one boosting round and test accuracy over the rounds."""
    X, y = planar_data(lambda a, b: a + 1.5 * b, 1500, 3.0, 0.04)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    runs = np.stack([_round_one_fitness(X_tr, y_tr, seed) for seed in range(42, 47)])

    rounds = np.arange(1, 26)
    evo = {"n_estimators": 25, "learning_rate": 0.15, "population_size": 60, "generations": 15,
           "max_nodes": 15, "random_state": 42}
    curves = {}
    for name, oblique in (("EvoGBM, oblique", True), ("EvoGBM, axis-aligned", False)):
        model = EvoGBMClassifier(oblique=oblique, **evo).fit(X_tr, y_tr)
        trees = list(model.trees_)
        curves[name] = []
        for m in rounds:
            model.trees_ = trees[:m]
            curves[name].append(100.0 * accuracy_score(y_te, model.predict(X_te)))
    kw = {"max_depth": 4, "learning_rate": 0.15, "random_state": 42}
    curves["XGBoost"] = [100.0 * accuracy_score(y_te, XGBClassifier(n_estimators=int(m), eval_metric="logloss", **kw)
                                                .fit(X_tr, y_tr).predict(X_te)) for m in rounds]
    curves["LightGBM"] = [100.0 * accuracy_score(y_te, LGBMClassifier(n_estimators=int(m), verbose=-1, **kw)
                                                 .fit(X_tr, y_tr).predict(X_te)) for m in rounds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.35), layout="constrained")
    gens = np.arange(1, runs.shape[1] + 1)
    for col, color, label, style in ((0, BLUE, "best tree", "-"), (1, MUTED, "population mean", "--")):
        mean, std = runs[:, :, col].mean(axis=0), runs[:, :, col].std(axis=0)
        ax1.fill_between(gens, mean - std, mean + std, color=color, alpha=0.15, lw=0)
        ax1.plot(gens, mean, color=color, ls=style, label=label)
    ax1.set(xlabel="generation $t$", ylabel="fitness", xticks=[1, 5, 10, 15])
    ax1.legend(loc="lower right")
    panel_label(ax1, "(a)")
    for (name, acc), color, style in zip(curves.items(), (BLUE, ORANGE, INK, MUTED), ("-", "-", "--", ":")):
        ax2.plot(rounds, acc, color=color, ls=style, label=name)
    ax2.set(xlabel="boosting round $m$", ylabel="test accuracy (%)", xticks=[1, 5, 10, 15, 20, 25], ylim=(87.6, 95.7))
    ax2.legend(loc="lower right", labelspacing=0.25, ncols=2, columnspacing=0.7, handlelength=1.3,
               handletextpad=0.4, borderaxespad=0.1, fontsize=7)
    panel_label(ax2, "(b)")
    save_fig(fig, os.path.join(out, "convergence.pdf"))
    return {
        "fitness_best_mean": runs[:, :, 0].mean(axis=0).round(1).tolist(),
        "fitness_pop_mean": runs[:, :, 1].mean(axis=0).round(1).tolist(),
        "fitness_best_std": runs[:, :, 0].std(axis=0).round(1).tolist(),
        "fitness_pop_std": runs[:, :, 1].std(axis=0).round(1).tolist(),
        "accuracy": {k: np.round(v, 2).tolist() for k, v in curves.items()},
    }


def permutation_shap(model, X, background, n_permutations=20, seed=42):
    """Monte Carlo permutation estimate of Shapley values on the raw margin."""
    rng = np.random.default_rng(seed)
    values = np.zeros(X.shape)
    for _ in range(n_permutations):
        current = background[rng.integers(0, len(background), size=len(X))].copy()
        previous = model.predict_raw(current)
        for feat in rng.permutation(X.shape[1]):
            current[:, feat] = X[:, feat]
            margin = model.predict_raw(current)
            values[:, feat] += margin - previous
            previous = margin
    return values / n_permutations


def figure_shap(out):
    """SHAP values against the native importance on WDBC."""
    data = load_breast_cancer()
    X_tr, X_te, y_tr, _ = train_test_split(data.data.astype(np.float32), data.target, test_size=0.25,
                                           random_state=42, stratify=data.target)
    model = EvoGBMClassifier(n_estimators=25, learning_rate=0.12, population_size=60, generations=15,
                             max_nodes=15, random_state=42).fit(X_tr, y_tr)
    shap = permutation_shap(model, X_te, X_tr[:80])
    share = np.abs(shap).mean(axis=0)
    share /= share.sum()
    gain = model.feature_importances_ / model.feature_importances_.sum()
    rho, p_value = spearmanr(share, gain)
    save_fig(plot_shap_summary(data.feature_names, shap, X_te, share, gain), os.path.join(out, "shap_wdbc.pdf"))
    top = np.argsort(share)[::-1][:10]
    return {"n_test": len(X_te), "rho": float(rho), "p": float(p_value),
            "top10": [str(data.feature_names[i]) for i in top]}


TREE_TEMPLATE = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,tikz}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,font=\scriptsize,
  split/.style={draw,line width=0.4pt,align=center,inner sep=2.5pt,fill=white,font=\fontsize{6.5}{7.9}\selectfont},
  leaf/.style={align=center,inner sep=2pt},
  edge/.style={line width=0.4pt},
  tag/.style={font=\tiny,fill=white,inner sep=1pt}]
%s
\end{tikzpicture}
\end{document}
"""


def figure_evolved_tree(out):
    """Write one WDBC tree as TikZ source; pdflatex turns it into the figure.

    The tree with the most active leaves is drawn, ties broken by the number of
    oblique splits, because small trees would not show all node types.
    """
    data = load_breast_cancer()
    X_tr, _, y_tr, _ = train_test_split(data.data.astype(np.float32), data.target, test_size=0.25,
                                        random_state=42, stratify=data.target)
    model = EvoGBMClassifier(n_estimators=20, learning_rate=0.15, population_size=60, generations=15,
                             max_nodes=15, random_state=42).fit(X_tr, y_tr)
    trees = model.trees_
    leaves = [active_leaves(t) for t in trees]

    def richness(tree):
        split = tree["feature_matrix"][:7] != -1
        filled = (np.abs(tree["leaf_weight_matrix"][7:15]) > 1e-4).sum()
        return 10 * filled + 3 * (split & (tree["feature_matrix_2"][:7] >= 0)).sum() + split.sum()

    chosen = int(np.argmax([richness(t) for t in trees]))
    t = trees[chosen]
    names = [str(s) for s in data.feature_names]
    nodes, lines = {}, []

    def place(k, x, depth):
        y = -2.05 * depth
        if t["feature_matrix"][k] == -1:
            weight = float(t["leaf_weight_matrix"][k])
            nodes[k] = {"leaf_weight": round(weight, 3)}
            lines.append(rf"\node[leaf] (n{k}) at ({x:.3f},{y:.3f}) {{${weight:+.3f}$\\{'benign' if weight > 0 else 'malignant'}}};")
            return
        f1, f2 = int(t["feature_matrix"][k]), int(t["feature_matrix_2"][k])
        w1, w2, theta = (float(t[key][k]) for key in ("weight_matrix_1", "weight_matrix_2", "threshold_matrix"))
        nodes[k] = {"f1": names[f1], "w1": round(w1, 2), "theta": round(theta, 3),
                    "nan": "right" if t["nan_direction_matrix"][k] else "left"}
        if f2 >= 0:
            phi = float(np.degrees(np.arctan2(w2, w1)))
            nodes[k].update(f2=names[f2], w2=round(w2, 2), phi=round(phi))
            sign = "+" if w2 >= 0 else "-"
            body = rf"${w1:.2f}$ {names[f1]}\\${sign}\,{abs(w2):.2f}$ {names[f2]}\\${{}}\ge {theta:.3f}$\\$\phi_{{{k}}}={phi:.0f}^\circ$"
        else:
            nodes[k].update(phi=0)
            body = rf"{names[f1]}\\${{}}\ge {theta:.3f}$\\(one feature)"
        lines.append(rf"\node[split] (n{k}) at ({x:.3f},{y:.3f}) {{{body}}};")
        children = (int(t["left_child_matrix"][k]), int(t["right_child_matrix"][k]))
        half = 13.75 / 2 ** (depth + 2)
        for side, child in enumerate(children):
            place(child, x + (half if side else -half), depth + 1)
            missing = bool(t["nan_direction_matrix"][k]) == bool(side)
            tag = ("yes" if side else "no") + (", NaN" if missing else "")
            lines.append(rf"\draw[edge] (n{k}.south) -- node[tag] {{{tag}}} (n{child}.north);")

    place(0, 0.0, 0)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "evolved_tree.tex"), "w", encoding="utf-8") as fh:
        fh.write(TREE_TEMPLATE % "\n".join(lines))
    return {
        "round": chosen + 1, "nodes": nodes, "leaves_per_tree": leaves,
        "mean_leaves": float(np.mean(leaves)), "share_below_8_leaves": float(np.mean(np.array(leaves) < 8)),
    }


def figure_search_budget(out):
    """Effect of the search budget per tree, from the stored folds of tree_search/."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tree_search"))
    from analyse import BUDGETS, budget_means, percent

    means = budget_means()
    best = means["first"].max(axis=1)
    styles = {
        "genetic": ("genetic (EvoGBM)", BLUE, "-", "o", BLUE),
        "random": ("random", ORANGE, "-", "s", ORANGE),
        "memetic": ("memetic", BLUE, "--", "o", "white"),
        "random_cuts": ("random + computed thresholds", ORANGE, "--", "s", "white"),
    }
    panels = (
        ("first", "(a) first tree", "gain (% of best found)"),
        ("loss30", "(b) first 30 trees", "change in test loss (%)"),
        ("loss", "(c) early stopping", "change in test loss (%)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.3), layout="constrained")
    numbers = {}
    for ax, (key, title, label) in zip(axes, panels):
        table = means[key]
        for search, (name, color, line, marker, face) in styles.items():
            if key == "first":
                values = [100 * (table[search, b] / best).mean() for b in BUDGETS]
            else:
                released = table["genetic", 816]
                values = [percent(np.log(table[search, b] / released).mean()) for b in BUDGETS]
            ax.plot(BUDGETS, values, color=color, ls=line, marker=marker, ms=3.6, mfc=face, label=name)
            numbers[f"{key}, {search}"] = np.round(values, 1).tolist()
        ax.set(xscale="log", xlabel="trees searched per round", ylabel=label, xticks=[100, 1000, 10000],
               xlim=(40, 19000))
        ax.minorticks_off()
        ax.set_title(title, loc="left")
        ax.axvline(816, color=MUTED, lw=0.6, ls=":", zorder=0)
    for ax in axes[1:]:
        ax.set_ylim(-13.5, 20.5)
        ax.axhline(0, color=MUTED, lw=0.6, zorder=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4,
               columnspacing=1.1, handlelength=2.2, handletextpad=0.5)
    save_fig(fig, os.path.join(out, "search_budget.pdf"))
    return numbers


FIGURES = {
    "oblique_geometry": figure_oblique_geometry,
    "taylor": figure_taylor,
    "decision_boundaries": figure_decision_boundaries,
    "convergence": figure_convergence,
    "shap_wdbc": figure_shap,
    "evolved_tree": figure_evolved_tree,
    "search_budget": figure_search_budget,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join(ROOT, "paper", "generated"))
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    apply_pub_style()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "figure_numbers.json")
    numbers = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            numbers = json.load(fh)
    for name in args.only:
        numbers[name] = FIGURES[name](args.out)
        print(name, json.dumps(numbers[name]))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(numbers, fh, indent=1)


if __name__ == "__main__":
    main()
