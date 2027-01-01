"""Draw the figures of the documentation site and the README.

Every chart is saved as SVG in a light and a dark version with a transparent
background. Lines, points and numbers come from models fitted in this script or
from the stored result files. The hero drawing of the home page is written as
an HTML fragment that takes its colours from the site's stylesheet.

Usage: python benchmarks/make_docs_figures.py [--out docs/assets]
"""

import argparse
import json
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_paper_figures import active_leaves, diagonal_bands, planar_data
from xgboost import XGBClassifier

from evogbm import EvoGBMClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Text, secondary text, lines, class colours and their region tints
THEMES = {
    "light": {"ink": "#111827", "muted": "#5b6577", "line": "#c5cbd5", "a": "#0f766e", "b": "#c2570c",
              "tint_a": "#dcefec", "tint_b": "#fbe9dc", "box": "#ffffff"},
    "dark": {"ink": "#eef0f5", "muted": "#a3a9b8", "line": "#3d4454", "a": "#2dd4bf", "b": "#fb923c",
             "tint_a": "#10302f", "tint_b": "#3a2415", "box": "#11141c"},
}
MODELS = ["EvoGBM", "LightGBM", "XGBoost", "CatBoost", "CART"]
MINUS = "\u2212"


def use_theme(t: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "svg.fonttype": "path", "svg.hashsalt": "evogbm",
        "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "legend.frameon": False,
        "text.color": t["ink"], "axes.labelcolor": t["muted"], "axes.titlecolor": t["ink"],
        "xtick.color": t["muted"], "ytick.color": t["muted"], "axes.edgecolor": t["line"],
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 3, "ytick.major.size": 3,
    })


def save(fig, out: str, name: str, theme: str) -> None:
    path = os.path.join(out, f"{name}-{theme}.svg")
    fig.savefig(path, transparent=True, metadata={"Date": None})
    plt.close(fig)
    with open(path, encoding="utf-8") as f:
        svg = f.read()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        # Shorter coordinates in the outlines; transforms keep their precision
        svg = re.sub(r' d="[^"]*"', lambda d: re.sub(r"\d+\.\d{3,}", lambda m: f"{float(m.group()):.2f}", d.group()), svg)
        f.write("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")


def draw_regions(ax, t, predict, X, y, half_width, resolution=260) -> None:
    grid = np.linspace(-half_width, half_width, resolution)
    xx, yy = np.meshgrid(grid, grid)
    proba = predict(np.c_[xx.ravel(), yy.ravel()].astype(np.float32)).reshape(xx.shape)
    ax.contourf(xx, yy, proba, levels=[-1.0, 0.5, 2.0], colors=[t["tint_a"], t["tint_b"]])
    ax.contour(xx, yy, proba, levels=[0.5], colors=t["ink"], linewidths=1.3)
    for cls, color, marker in ((0, t["a"], "o"), (1, t["b"], "^")):
        ax.scatter(X[y == cls, 0], X[y == cls, 1], s=13, c=color, marker=marker, linewidths=0)
    ax.set_aspect("equal")
    ax.set_xlim(-half_width, half_width)
    ax.set_ylim(-half_width, half_width)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])


def head_to_head(out: str) -> None:
    """XGBoost and EvoGBM on a tilted plane: the experiment of compare_with_xgboost.py."""
    rng = np.random.default_rng(42)
    X = rng.uniform(-3.0, 3.0, size=(1000, 2)).astype(np.float32)
    y = ((X[:, 0] + 1.4 * X[:, 1]) >= 0).astype(int)
    flip = rng.random(1000) < 0.04
    y[flip] = 1 - y[flip]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    models = {
        "XGBoost, depth 4": XGBClassifier(n_estimators=25, max_depth=4, learning_rate=0.15, random_state=42),
        "EvoGBM, depth 3": EvoGBMClassifier(n_estimators=25, learning_rate=0.15, population_size=50,
                                            generations=12, max_nodes=15, random_state=42),
    }
    for model in models.values():
        model.fit(X_tr, y_tr)
    for theme, t in THEMES.items():
        use_theme(t)
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharex=True, sharey=True, layout="constrained")
        for ax, (name, model) in zip(axes, models.items()):
            draw_regions(ax, t, lambda g, m=model: m.predict_proba(g)[:, 1], X_te, y_te, 3.1)
            accuracy = 100.0 * accuracy_score(y_te, model.predict(X_te))
            ax.set_title(f"{name}: {accuracy:.1f}% test accuracy", loc="left")
            ax.set_xlabel("$x_1$")
        axes[0].set_ylabel("$x_2$")
        save(fig, out, "boundary-comparison", theme)


def decision_boundaries(out: str) -> None:
    """Four models on two planes: the experiment of Figure 4 of the paper."""
    planes = {
        "Tilted line": planar_data(lambda a, b: a + 1.5 * b, 600, 2.5, 0.05),
        "XOR": planar_data(lambda a, b: a * b, 600, 2.5, 0.05),
    }
    evo = {"n_estimators": 25, "learning_rate": 0.15, "population_size": 50, "generations": 12,
           "max_nodes": 15, "random_state": 42}
    makers = {
        "CART": lambda: DecisionTreeClassifier(max_depth=4, random_state=42),
        "XGBoost": lambda: XGBClassifier(n_estimators=25, max_depth=4, learning_rate=0.15, random_state=42),
        "EvoGBM, one feature": lambda: EvoGBMClassifier(oblique=False, **evo),
        "EvoGBM, oblique": lambda: EvoGBMClassifier(oblique=True, **evo),
    }
    fitted = []
    for plane, (X, y) in planes.items():
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        fitted.append((plane, X_te, y_te, {name: make().fit(X_tr, y_tr) for name, make in makers.items()}))
    for theme, t in THEMES.items():
        use_theme(t)
        fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.1), sharex=True, sharey=True, layout="constrained")
        for row, (plane, X_te, y_te, models) in zip(axes, fitted):
            for ax, (name, model) in zip(row, models.items()):
                draw_regions(ax, t, lambda g, m=model: m.predict_proba(g)[:, 1], X_te, y_te, 2.6)
                ax.set_title(f"{name}\n{100.0 * accuracy_score(y_te, model.predict(X_te)):.1f}%", loc="left")
            row[0].set_ylabel(plane, color=t["ink"])
        save(fig, out, "decision-boundaries", theme)


def mean_ranks(out: str) -> None:
    """Mean ranks of the 29 cross-validated datasets, with the Nemenyi critical difference."""
    with open(os.path.join(ROOT, "benchmarks", "results_30datasets.json"), encoding="utf-8") as f:
        results = json.load(f)
    panels = [("binary_auc", "Binary, AUC (15 datasets)"), ("multiclass_acc", "Multi-class, accuracy (7)"),
              ("regression_r2", "Regression, $R^2$ (7)")]
    for theme, t in THEMES.items():
        use_theme(t)
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6), sharey=True, layout="constrained")
        rows = np.arange(len(MODELS))[::-1]
        for ax, (key, title) in zip(axes, panels):
            stats = results["stats"][key]
            rank = dict(zip(results["models"], stats["mean_ranks"]))
            best = rank["EvoGBM"]
            ax.axvspan(best, best + stats["nemenyi_cd"], color=t["tint_a"], lw=0)
            for r, model in zip(rows, MODELS):
                color = t["a"] if model == "EvoGBM" else t["muted"]
                ax.hlines(r, 1, rank[model], color=t["line"], lw=1)
                ax.plot(rank[model], r, "o", ms=7, color=color)
                ax.annotate(f"{rank[model]:.2f}", (rank[model], r), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=9, color=t["ink"])
            ax.set_title(title, loc="left")
            ax.set_xlim(1, 5.75)
            ax.set_ylim(-0.6, len(MODELS) - 0.4)
            ax.set_xticks([1, 2, 3, 4, 5])
            ax.set_yticks(rows, MODELS)
            ax.tick_params(axis="y", length=0, labelcolor=t["ink"])
            ax.spines["left"].set_visible(False)
            ax.set_xlabel("mean rank (1 is best)")
        save(fig, out, "mean-ranks", theme)


def workflow(out: str) -> None:
    """One boosting round as five numbered boxes."""
    boxes = {
        "g": (0.0, 2.3, "1  Gradients", "$g_i$, $h_i$ of the loss at\nthe current prediction"),
        "p": (3.35, 2.3, "2  Initial population", "60 random trees with\ndepths 1, 2 and 3"),
        "e": (7.0, 2.3, "3  Evaluate", "leaf values in closed form,\nthen gain minus leaf penalty"),
        "b": (7.0, 0.0, "3  Breed", "keep elites, select parents,\ncross over, mutate"),
        "t": (3.35, 0.0, "4  Best tree", "best tree seen in\n15 generations"),
        "u": (0.0, 0.0, "5  Update", "add the tree, scaled by\nthe learning rate"),
    }
    width, height = 2.75, 1.35
    for theme, t in THEMES.items():
        use_theme(t)
        fig, ax = plt.subplots(figsize=(9.6, 4.1))
        fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
        ax.set_xlim(-0.35, 10.35)
        ax.set_ylim(-0.55, 4.3)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((6.65, -0.35), width + 0.7, 4.35, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=t["tint_a"], ec="none"))
        ax.text(6.95, 3.79, "repeated for 15 generations", color=t["a"], fontsize=10, va="center")
        for x, y, head, body in boxes.values():
            ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=t["box"], ec=t["line"], lw=1))
            ax.text(x + 0.18, y + height - 0.3, head, fontsize=11.5, fontweight="semibold", va="center")
            ax.text(x + 0.18, y + 0.47, body, fontsize=10, color=t["muted"], va="center", linespacing=1.35)

        def arrow(start, end):
            ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": t["muted"], "lw": 1.1,
                                                    "shrinkA": 2, "shrinkB": 2, "mutation_scale": 11})

        middle = 2.3 + height / 2
        arrow((width, middle), (3.35, middle))
        arrow((3.35 + width, middle), (7.0, middle))
        arrow((8.95, 2.3), (8.95, height))
        arrow((7.8, height), (7.8, 2.3))
        arrow((6.65, height / 2), (3.35 + width, height / 2))
        arrow((3.35, height / 2), (width, height / 2))
        arrow((width / 2, height), (width / 2, 2.3))
        ax.text(width / 2 + 0.14, (height + 2.3) / 2, "next round", color=t["muted"], fontsize=10, va="center")
        save(fig, out, "workflow", theme)


def evolved_tree(out: str) -> None:
    """Boosting round 6 on the Breast Cancer data: the evolved tree shown in the paper."""
    data = load_breast_cancer()
    X_tr, _, y_tr, _ = train_test_split(data.data, data.target, test_size=0.25, random_state=42,
                                        stratify=data.target)
    model = EvoGBMClassifier(n_estimators=20, learning_rate=0.15, population_size=60, generations=15,
                             max_nodes=15, random_state=42).fit(X_tr, y_tr)
    tree = model.trees_[5]
    assert active_leaves(tree) == 8

    def label(k):
        f1, f2 = int(tree["feature_matrix"][k]), int(tree["feature_matrix_2"][k])
        theta = f"$\\geq$ {tree['threshold_matrix'][k]:.2f}".replace("-", MINUS)
        if f2 < 0:
            return f"{data.feature_names[f1]}\n{theta}"
        w1, w2 = tree["weight_matrix_1"][k], tree["weight_matrix_2"][k]
        first = f"{w1:.2f} {data.feature_names[f1]}".replace("-", MINUS)
        return f"{first}\n{'+' if w2 >= 0 else MINUS} {abs(w2):.2f} {data.feature_names[f2]}\n{theta}"

    for theme, t in THEMES.items():
        use_theme(t)
        fig, ax = plt.subplots(figsize=(8.6, 4.5))
        fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
        ax.set_xlim(-0.05, 8.05)
        ax.set_ylim(-0.45, 3.45)
        ax.axis("off")

        def place(k, x, level):
            y = 3 - level
            if tree["feature_matrix"][k] == -1:
                w = float(tree["leaf_weight_matrix"][k])
                color = t["b"] if w < 0 else t["a"]
                ax.text(x, y, f"{w:+.2f}".replace("-", MINUS), ha="center", va="center", fontsize=11,
                        color=color, fontweight="semibold")
                ax.text(x, y - 0.24, "malignant" if w < 0 else "benign", ha="center", va="center", fontsize=9,
                        color=color)
                return
            nan_right = int(tree["nan_direction_matrix"][k]) == 1
            for child, side, yes in ((int(tree["left_child_matrix"][k]), -1, False),
                                     (int(tree["right_child_matrix"][k]), 1, True)):
                cx = x + side * 2.0 / 2 ** level
                leaf = tree["feature_matrix"][child] == -1
                ax.plot([x, cx], [y - 0.3, y - 1 + (0.14 if leaf else 0.3)], color=t["line"], lw=1.1, zorder=1)
                text = ("yes" if yes else "no") + (", NaN" if yes == nan_right else "")
                ax.text((x + cx) / 2, y - 0.5, text, ha="center", va="center", fontsize=8.5, color=t["muted"],
                        bbox={"fc": t["box"], "ec": "none", "pad": 1.2}, zorder=2)
                place(child, cx, level + 1)
            ax.text(x, y, label(k), ha="center", va="center", fontsize=8.8, linespacing=1.3, zorder=3,
                    bbox={"fc": t["box"], "ec": t["line"], "lw": 1, "boxstyle": "round,pad=0.45,rounding_size=0.25"})

        place(0, 4.0, 0)
        save(fig, out, "evolved-tree", theme)


def hero(out: str) -> None:
    """Inline SVG of one oblique split and the smallest CART tree with no more errors."""
    X, y, stump, cart, info = diagonal_bands()
    scale, left, top, half = 64.0, 40.0, 16.0, 2.5
    size = 2 * half * scale

    def px(v):
        return left + (v + half) * scale

    def py(v):
        return top + (half - v) * scale

    lines = [
        f'<svg viewBox="0 0 {left + size + 20:.0f} {top + size + 30:.0f}" role="img" '
        f'aria-label="{info["n"]} points split by one oblique line with {info["oblique_errors"]} errors, and by a '
        f'CART tree with {info["cart_leaves"]} leaves and {info["cart_errors"]} errors">',
        f'<rect x="{left}" y="{top}" width="{size}" height="{size}" fill="none" stroke="var(--evo-plot-axis)"/>',
    ]
    for cls, var in ((0, "a"), (1, "b")):
        dots = "".join(f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="2.6"/>' for a, b in X[y == cls]
                       if abs(a) < half and abs(b) < half)
        lines.append(f'<g fill="var(--evo-plot-{var})">{dots}</g>')

    # CART boundary: edges between cells of the grid spanned by its thresholds
    cuts = [[-half, half], [-half, half]]
    for f, v in zip(cart.tree_.feature, cart.tree_.threshold):
        if f >= 0:
            cuts[f].append(float(v))
    xs, ys = (sorted(set(c)) for c in cuts)
    mid = [np.array([(a + b) / 2 for a, b in zip(c, c[1:])]) for c in (xs, ys)]
    cells = cart.predict(np.array([[a, b] for a in mid[0] for b in mid[1]], dtype=np.float32))
    cells = cells.reshape(len(mid[0]), len(mid[1]))
    path = []
    for i in range(len(mid[0])):
        for j in range(len(mid[1])):
            if i + 1 < len(mid[0]) and cells[i, j] != cells[i + 1, j]:
                path.append(f"M{px(xs[i + 1]):.1f} {py(ys[j]):.1f}V{py(ys[j + 1]):.1f}")
            if j + 1 < len(mid[1]) and cells[i, j] != cells[i, j + 1]:
                path.append(f"M{px(xs[i]):.1f} {py(ys[j + 1]):.1f}H{px(xs[i + 1]):.1f}")
    lines.append(f'<path d="{"".join(path)}" fill="none" stroke="var(--evo-plot-stair)" stroke-width="2"/>')

    # Oblique line w1*z1 + w2*z2 = theta on standardized features, drawn in raw units
    tree = stump.trees_[0]
    f1, f2 = int(tree["feature_matrix"][0]), int(tree["feature_matrix_2"][0])
    weights = np.zeros(2)
    weights[f1], weights[f2] = tree["weight_matrix_1"][0], tree["weight_matrix_2"][0]
    mean = np.array([stump.encoder_.numeric_means_[i] for i in range(2)])
    std = np.array([stump.encoder_.numeric_stds_[i] for i in range(2)])
    raw = weights / std
    offset = float(tree["threshold_matrix"][0]) + float(raw @ mean)
    ends = []
    for a in (-half, half):
        b = (offset - raw[0] * a) / raw[1]
        if abs(b) > half:
            b = np.copysign(half, b)
            a = (offset - raw[1] * b) / raw[0]
        ends.append((px(a), py(b)))
    (x0, y0), (x1, y1) = ends
    lines.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="var(--evo-text)" '
                 'stroke-width="2.5"/>')

    for v in (-2, 0, 2):
        tick = str(v).replace("-", MINUS)
        lines.append(f'<text x="{px(v):.0f}" y="{top + size + 18:.0f}" text-anchor="middle">{tick}</text>')
        lines.append(f'<text x="{left - 8:.0f}" y="{py(v) + 4:.0f}" text-anchor="end">{tick}</text>')
    lines.append("</svg>")
    with open(os.path.join(out, "hero.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("hero:", info)


FIGURES = [hero, workflow, mean_ranks, head_to_head, decision_boundaries, evolved_tree]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "assets"))
    parser.add_argument("--only", nargs="+", choices=[f.__name__ for f in FIGURES])
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for figure in FIGURES:
        if args.only is None or figure.__name__ in args.only:
            figure(args.out)
            print(f"{figure.__name__} done")


if __name__ == "__main__":
    main()
