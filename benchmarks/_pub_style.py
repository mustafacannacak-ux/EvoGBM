"""Shared matplotlib style for the figures of the paper and its supplement.

Figures are drawn at their printed size, so the font sizes below are the sizes
on the page. Latin Modern, the font of the manuscript, is used when a TeX
installation provides it; otherwise matplotlib's own Computer Modern is used.
"""

import os
import shutil
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# Text width of the elsarticle preprint layout, in inches
TEXT_WIDTH = 5.4

INK = "#191919"
MUTED = "#666666"
BLUE = "#257de0"
ORANGE = "#f47230"
BLUE_TINT = "#dfeafa"
ORANGE_TINT = "#fdebe1"

# Light to dark: low to high feature values
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#b9d3f3", "#257de0", "#0b2545"])


def _latin_modern() -> list:
    """Register Latin Modern Roman from the TeX tree, if there is one."""
    if shutil.which("kpsewhich") is None:
        return []
    for name in ("lmroman10-regular.otf", "lmroman10-italic.otf", "lmroman10-bold.otf"):
        found = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        if not found:
            return []
        font_manager.fontManager.addfont(found)
    return ["Latin Modern Roman"]


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": _latin_modern() + ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 3,
    })


def panel_label(ax, text: str) -> None:
    """Panel caption such as "(a) CART", left-aligned above the axes."""
    ax.set_title(text, loc="left", pad=4)


def save_fig(fig, path: str) -> None:
    """Save at the drawn size; the suffix selects vector PDF or 300 dpi PNG."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    # Without a date the PDF only changes when the figure does
    metadata = {"CreationDate": None} if path.endswith(".pdf") else None
    fig.savefig(path, dpi=300, facecolor="white", metadata=metadata)
    plt.close(fig)


def plot_decision_regions(ax, predict, X_test, y_test, limits, resolution=700) -> None:
    """Predicted class as a pale background, p = 0.5 as a line, test rows as points."""
    (x0, x1), (y0, y1) = limits
    xx, yy = np.meshgrid(np.linspace(x0, x1, resolution), np.linspace(y0, y1, resolution))
    proba = predict(np.c_[xx.ravel(), yy.ravel()].astype(np.float32)).reshape(xx.shape)
    ax.contourf(xx, yy, proba, levels=[-1.0, 0.5, 2.0], colors=[BLUE_TINT, ORANGE_TINT])
    ax.contour(xx, yy, proba, levels=[0.5], colors=INK, linewidths=0.8)
    scatter_classes(ax, X_test, y_test)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)


def scatter_classes(ax, X, y, size=6.0) -> None:
    for cls, color, marker in ((0, BLUE, "o"), (1, ORANGE, "^")):
        ax.scatter(X[y == cls, 0], X[y == cls, 1], s=size, c=color, marker=marker, linewidths=0, label=f"class {cls}")


def _swarm_offsets(x: np.ndarray, span: float, half_height: float = 0.36) -> np.ndarray:
    """Vertical offsets that spread points sharing a similar x value."""
    bins = np.floor((x - x.min()) / max(span / 90.0, 1e-12)).astype(int)
    offsets = np.zeros(len(x))
    largest = max(np.bincount(bins).max(), 8)
    step = 2.0 * half_height / largest
    for b in np.unique(bins):
        members = np.flatnonzero(bins == b)
        rank = np.arange(len(members))
        offsets[members] = step * ((rank + 1) // 2) * np.where(rank % 2, 1.0, -1.0)
    return offsets


def plot_shap_summary(names, shap_values, feature_values, shap_share, gain_share, n_show=10):
    """Beeswarm of SHAP values next to both normalised importance measures.

    Features are sorted by mean absolute SHAP value; both panels share the rows.
    """
    order = np.argsort(shap_share)[::-1][:min(n_show, len(names))]
    rows = np.arange(len(order))[::-1]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH, 0.95 + 0.2 * max(len(order), 4)), sharey=True,
        gridspec_kw={"width_ratios": [1.45, 1.0]}, layout="constrained",
    )
    span = float(np.ptp(shap_values[:, order])) or 1.0
    points = None
    for row, feat in zip(rows, order):
        x = shap_values[:, feat]
        values = feature_values[:, feat].astype(float)
        known = ~np.isnan(values)
        if known.any():
            low, high = np.percentile(values[known], [5, 95])
            if high - low < 1e-8:
                low, high = low - 1.0, high + 1.0
            scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
        else:
            scaled = np.zeros(len(x))
        y = row + _swarm_offsets(x, span)
        if (~known).any():
            ax1.scatter(x[~known], y[~known], s=3.0, c="#b5b5b5", linewidths=0)
        points = ax1.scatter(x[known], y[known], s=3.0, c=scaled[known], cmap=VALUE_CMAP, vmin=0, vmax=1, linewidths=0)
    ax1.axvline(0.0, color=INK, lw=0.5, zorder=0)
    ax1.set_yticks(rows, [str(names[i])[:26] for i in order])
    ax1.tick_params(axis="y", length=0)
    ax1.set_ylim(-0.6, len(order) - 0.4)
    ax1.set_xlabel("SHAP value")
    panel_label(ax1, "(a)")
    bar = fig.colorbar(points, ax=ax1, location="right", fraction=0.03, pad=0.01, aspect=30)
    bar.set_ticks([0, 1], labels=["low", "high"])
    bar.ax.tick_params(length=0)
    bar.outline.set_visible(False)
    bar.set_label("feature value", labelpad=-10)

    ax2.hlines(rows, shap_share[order], gain_share[order], color="#c4c4c4", lw=0.8, zorder=1)
    ax2.scatter(shap_share[order], rows, s=16, c=BLUE, marker="o", linewidths=0, label=r"mean $|\mathrm{SHAP}|$", zorder=3)
    ax2.scatter(gain_share[order], rows, s=18, c=ORANGE, marker="D", linewidths=0, label=r"$\mathcal{I}_f$", zorder=2)
    ax2.set_xlim(left=0.0)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("share of total importance")
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 0.995), ncols=2, handletextpad=0.1, columnspacing=0.8,
               borderpad=0.1, borderaxespad=0.1)
    panel_label(ax2, "(b)")
    return fig
