"""
Shared Q1 Academic Publication Style for EvoBoost Figures
=========================================================
Provides unified serif typography (STIX math), a muted colorblind-safe
academic palette, despined axes, diverging colormaps, and 300 DPI 24-bit RGB
PNG export (stripping alpha/SMask for clean Overleaf pdflatex compilation).
"""

import os
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image


PALETTE = {
    "navy": "#1B4F72",
    "navy_light": "#EBF5FB",
    "crimson": "#A93226",
    "crimson_light": "#FDEDEC",
    "teal": "#117A65",
    "teal_light": "#E8F8F5",
    "ochre": "#B9770E",
    "ochre_light": "#FEF5E7",
    "charcoal": "#2C3E50",
    "slate": "#5D6D7E",
    "grid": "#CBD5E1",
    "bg_soft": "#F8F9FA",
    "white": "#FFFFFF",
}


def apply_pub_style() -> None:
    """Applies unified Q1 Elsevier serif/STIX matplotlib rcParams."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": PALETTE["charcoal"],
        "axes.linewidth": 0.85,
        "axes.facecolor": PALETTE["white"],
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["charcoal"],
        "axes.labelsize": 10.0,
        "axes.labelweight": "normal",
        "axes.labelcolor": PALETTE["charcoal"],
        "figure.facecolor": PALETTE["white"],
        "xtick.color": PALETTE["charcoal"],
        "ytick.color": PALETTE["charcoal"],
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.55,
        "grid.linestyle": ":",
        "grid.alpha": 0.65,
        "legend.frameon": True,
        "legend.facecolor": PALETTE["white"],
        "legend.edgecolor": PALETTE["grid"],
        "legend.framealpha": 0.95,
        "legend.fontsize": 8.8,
    })


def despine(ax) -> None:
    """Hides top and right spines for clean journal plots."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_diverging_cmap() -> LinearSegmentedColormap:
    """Returns a muted navy-white-crimson diverging colormap."""
    return LinearSegmentedColormap.from_list(
        "pub_navy_crimson",
        [PALETTE["navy"], PALETTE["bg_soft"], PALETTE["crimson"]],
        N=256,
    )


def save_pub_fig(fig, path: str, dpi: int = 300, pad_inches: float = 0.06) -> None:
    """Saves figure at high DPI and converts in-place to 24-bit RGB PNG."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=pad_inches,
    )
    plt.close(fig)

    with Image.open(path) as img:
        rgb_img = img.convert("RGB")
        rgb_img.save(path, format="PNG", dpi=(dpi, dpi), optimize=True)
