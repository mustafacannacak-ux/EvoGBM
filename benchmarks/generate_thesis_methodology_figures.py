"""
Generate Publication-Quality Figures for Thesis Chapter 3 (Methodology)
========================================================================
1. fig3_1_workflow.png        : Full architecture flowchart (Bilevel Boosting + GA)
2. fig3_2_oblique_geometry.png: Geometric comparison (Axis-aligned staircase vs Oblique cut)
3. fig3_3_chromosome_dna.png  : Tree topology & 0-based SoA chromosome encoding diagram
4. fig3_4_taylor_parabola.png : 2nd-Order Taylor quadratic approximation & L2 leaf regularization
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pub_style import PALETTE, apply_pub_style, despine, save_pub_fig

apply_pub_style()

# Output directory
out_dir = r"d:\Yedek\evoboost\thesis\figures"
os.makedirs(out_dir, exist_ok=True)


def generate_fig3_1_workflow():
    """Generates Figure: Complete Five-Stage Architectural Flowchart of EvoBoost."""
    fig, ax = plt.subplots(figsize=(13.6, 7.2), dpi=300)
    ax.set_facecolor(PALETTE["white"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 0.96)
    ax.axis("off")

    # Outer Boosting Box (reclaimed top space after removing suptitle)
    outer_box = patches.FancyBboxPatch(
        (0.02, 0.045), 0.96, 0.885, boxstyle="round,pad=0.012",
        ec=PALETTE["slate"], fc="#FAFBFC", lw=1.3, ls="--"
    )
    ax.add_patch(outer_box)
    ax.text(
        0.042, 0.905, r"Boosting Round $m \in \{1, \dots, M\}$",
        fontsize=11.5, fontweight="bold", va="center", color=PALETTE["charcoal"]
    )

    # Stage 1: Loss & Residuals (Top Left)
    s1 = patches.FancyBboxPatch(
        (0.095, 0.695), 0.275, 0.16, boxstyle="round,pad=0.012",
        ec=PALETTE["charcoal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(s1)
    ax.text(
        0.2325, 0.818, "1. Loss & Residuals", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.2325, 0.746,
        r"$g_i = \partial l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i$" + "\n" +
        r"$h_i = \partial^2 l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i^2$",
        ha="center", va="center", fontsize=10.2, color=PALETTE["charcoal"], linespacing=1.45
    )

    # Stage 2: Population Initialization (Top Right)
    s2 = patches.FancyBboxPatch(
        (0.44, 0.695), 0.34, 0.16, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(s2)
    ax.text(
        0.61, 0.818, "2. Population Initialization", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=PALETTE["navy"]
    )
    ax.text(
        0.61, 0.746,
        r"$\mathcal{P}_0 = \{\mathbf{C}_1, \dots, \mathbf{C}_{N_p}\}$" + "\n" +
        r"Mixed-Depth SoA Oblique Chromosomes",
        ha="center", va="center", fontsize=10.0, color=PALETTE["charcoal"], linespacing=1.45
    )

    # Arrow Stage 1 -> Stage 2
    ax.annotate(
        "", xy=(0.422, 0.775), xytext=(0.386, 0.775),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.5, color=PALETTE["navy"])
    )

    # Stage 3: Evolutionary Loop Box (Inner Loop on Right)
    ga_box = patches.FancyBboxPatch(
        (0.415, 0.085), 0.545, 0.54, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc="#F4F8FB", lw=1.3
    )
    ax.add_patch(ga_box)
    ax.text(
        0.6875, 0.598, r"3. Evolutionary Generations ($t = 1, \dots, G_{\max}$)",
        fontsize=11.2, fontweight="bold", color=PALETTE["navy"], ha="center", va="center"
    )

    # Arrow Stage 2 -> Stage 3
    ax.annotate(
        "", xy=(0.61, 0.642), xytext=(0.61, 0.680),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.5, color=PALETTE["navy"])
    )

    # Inside GA: Leaf Aggregates
    g1 = patches.FancyBboxPatch(
        (0.432, 0.388), 0.228, 0.165, boxstyle="round,pad=0.010",
        ec=PALETTE["teal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(g1)
    ax.text(
        0.546, 0.518, "Leaf Aggregates", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=PALETTE["teal"]
    )
    ax.text(
        0.546, 0.440,
        r"$G_j = \sum_{i \in I_j} g_i, \; H_j = \sum_{i \in I_j} h_i$" + "\n" +
        r"$w_j^* = -\frac{G_j}{H_j + \lambda}$",
        ha="center", va="center", fontsize=9.8, color=PALETTE["charcoal"], linespacing=1.78
    )

    # Inside GA: Taylor Fitness
    g2 = patches.FancyBboxPatch(
        (0.712, 0.388), 0.230, 0.165, boxstyle="round,pad=0.010",
        ec=PALETTE["teal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(g2)
    ax.text(
        0.827, 0.518, "Taylor Fitness (Gain)", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=PALETTE["teal"]
    )
    ax.text(
        0.827, 0.440,
        r"$\mathrm{Fitness}(\mathbf{C}) = \frac{1}{2}\sum_{j} \frac{G_j^2}{H_j+\lambda} - \gamma |\mathcal{T}_{\mathrm{reach}}|$",
        ha="center", va="center", fontsize=9.2, color=PALETTE["charcoal"]
    )

    # Arrow g1 -> g2
    ax.annotate(
        "", xy=(0.698, 0.470), xytext=(0.674, 0.470),
        arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.25", lw=1.4, color=PALETTE["teal"])
    )

    # Inside GA: Genetic Operators
    g3 = patches.FancyBboxPatch(
        (0.435, 0.112), 0.505, 0.20, boxstyle="round,pad=0.010",
        ec=PALETTE["charcoal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(g3)
    ax.text(
        0.6875, 0.282, "Genetic Operators & Reproduction", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.6875, 0.188,
        "• Elitism: Preserve Best Chromosome $\\mathbf{C}^*$\n"
        "• Tournament Selection ($k_{\\mathrm{tour}}$) & Subtree Crossover\n"
        "• Perturb $(\\phi_k', \\theta_k', \\alpha_k')$, Toggle, NaN Flip, Split/Prune",
        ha="center", va="center", fontsize=9.3, color=PALETTE["charcoal"], linespacing=1.48
    )

    # Arrows inside GA loop (g2 -> g3 -> g1)
    ax.annotate(
        "", xy=(0.78, 0.326), xytext=(0.8225, 0.374),
        arrowprops=dict(arrowstyle="->,head_width=0.26,head_length=0.26", lw=1.35, color=PALETTE["navy"])
    )
    ax.annotate(
        "", xy=(0.555, 0.374), xytext=(0.595, 0.326),
        arrowprops=dict(arrowstyle="->,head_width=0.26,head_length=0.26", lw=1.35, color=PALETTE["navy"])
    )

    # Stage 4: Optimal Weak Tree (Middle Left)
    s4 = patches.FancyBboxPatch(
        (0.095, 0.382), 0.275, 0.18, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(s4)
    ax.text(
        0.2325, 0.525, "4. Optimal Weak Tree", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=PALETTE["navy"]
    )
    ax.text(
        0.2325, 0.440,
        "Decode Elite $\\mathbf{C}^*$\n"
        "Assign Analytical Weights $w_j^*$\n"
        "Construct Weak Learner $f_m(\\mathbf{x})$",
        ha="center", va="center", fontsize=9.8, color=PALETTE["charcoal"], linespacing=1.42
    )

    # Arrow Stage 3 (GA Box left edge) -> Stage 4 (Right edge)
    ax.annotate(
        "", xy=(0.384, 0.472), xytext=(0.402, 0.472),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.5, color=PALETTE["navy"])
    )

    # Stage 5: Ensemble Update with Shrinkage (Bottom Left)
    s5 = patches.FancyBboxPatch(
        (0.095, 0.105), 0.275, 0.175, boxstyle="round,pad=0.012",
        ec=PALETTE["charcoal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(s5)
    ax.text(
        0.2325, 0.242, "5. Ensemble Update", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.2325, 0.162,
        r"$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \, f_m(\mathbf{x})$" + "\n" +
        r"Shrinkage Factor $\eta \in (0, 1]$",
        ha="center", va="center", fontsize=9.8, color=PALETTE["charcoal"], linespacing=1.45
    )

    # Arrow Stage 4 -> Stage 5
    ax.annotate(
        "", xy=(0.2325, 0.295), xytext=(0.2325, 0.366),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.5, color=PALETTE["navy"])
    )

    # Loop back arrow from Stage 5 left side up to Stage 1 left side
    ax.plot([0.080, 0.054, 0.054], [0.192, 0.192, 0.775], color=PALETTE["crimson"], lw=1.6, ls="-.")
    ax.annotate(
        "", xy=(0.082, 0.775), xytext=(0.054, 0.775),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.6, color=PALETTE["crimson"])
    )
    ax.text(
        0.039, 0.484, r"Next Iteration ($m \leftarrow m+1$)",
        rotation=90, ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["crimson"]
    )

    save_path = os.path.join(out_dir, "fig3_1_workflow.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


def generate_fig3_2_oblique_geometry():
    """Generates Figure: Axis-Aligned Staircase vs Bivariate Oblique Hyperplane."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)
    np.random.seed(42)

    n = 120
    x1_c0 = np.random.uniform(-2.2, 1.2, n)
    x2_c0 = -0.8 * x1_c0 - 0.7 + np.random.normal(0, 0.35, n)

    x1_c1 = np.random.uniform(-1.2, 2.2, n)
    x2_c1 = -0.8 * x1_c1 + 0.7 + np.random.normal(0, 0.35, n)

    # ------------------ (a) Axis-Aligned Tree ------------------
    ax1 = axes[0]
    ax1.set_facecolor(PALETTE["white"])
    ax1.scatter(
        x1_c0, x2_c0, c=PALETTE["crimson"], marker="o", s=34, alpha=0.82,
        edgecolors="white", linewidths=0.4, label="Class 0 ($y=0$)"
    )
    ax1.scatter(
        x1_c1, x2_c1, c=PALETTE["teal"], marker="^", s=38, alpha=0.82,
        edgecolors="white", linewidths=0.4, label="Class 1 ($y=1$)"
    )

    steps = [
        ((-2.5, -1.2), (1.5, 1.5)),
        ((-1.2, -1.2), (1.5, 0.7)),
        ((-1.2, -0.4), (0.7, 0.7)),
        ((-0.4, -0.4), (0.7, 0.0)),
        ((-0.4, 0.4), (0.0, 0.0)),
        ((0.4, 0.4), (0.0, -0.7)),
        ((0.4, 1.2), (-0.7, -0.7)),
        ((1.2, 1.2), (-0.7, -1.5)),
        ((1.2, 2.5), (-1.5, -1.5)),
    ]
    for idx, (seg_x, seg_y) in enumerate(steps):
        lbl = r"Orthogonal Splits ($x_k \leq \theta$)" if idx == 0 else None
        ax1.plot(seg_x, seg_y, color=PALETTE["charcoal"], linestyle="--", linewidth=2.0, label=lbl)

    ax1.set_title(r"(a) Axis-Aligned Tree (Staircase, $D \geq 5$)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Feature $x_1$", fontsize=10.5)
    ax1.set_ylabel(r"Feature $x_2$", fontsize=10.5)
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-2.5, 2.5)
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=8.8)

    # ------------------ (b) Bivariate Oblique (EvoBoost) ------------------
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["white"])
    ax2.scatter(
        x1_c0, x2_c0, c=PALETTE["crimson"], marker="o", s=34, alpha=0.82,
        edgecolors="white", linewidths=0.4, label="Class 0 ($y=0$)"
    )
    ax2.scatter(
        x1_c1, x2_c1, c=PALETTE["teal"], marker="^", s=38, alpha=0.82,
        edgecolors="white", linewidths=0.4, label="Class 1 ($y=1$)"
    )

    x_vals = np.linspace(-2.5, 2.5, 100)
    y_vals = -0.8 * x_vals
    ax2.plot(
        x_vals, y_vals, color=PALETTE["navy"], linewidth=2.3,
        label=r"Oblique Hyperplane: $\mathbf{w}^T \mathbf{x} = \theta$"
    )

    w_vec = [0.8 / np.sqrt(0.8**2 + 1.0**2), 1.0 / np.sqrt(0.8**2 + 1.0**2)]
    ax2.quiver(
        0.0, 0.0, w_vec[0], w_vec[1], angles="xy", scale_units="xy", scale=1.05,
        color=PALETTE["crimson"], width=0.015, label=r"Unit Normal $\mathbf{w} \in S^1$ ($\|\mathbf{w}\|_2=1$)"
    )

    ax2.text(
        0.65, 0.72, r"$\phi \approx 51.3^\circ$" + "\n" + r"$\mathbf{w}=[\cos\phi, \sin\phi]^T$",
        fontsize=9.5, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.32", fc=PALETTE["white"], ec=PALETTE["navy"], lw=0.9, alpha=0.96)
    )

    ax2.set_title(r"(b) EvoBoost Bivariate Oblique Split ($D = 1$)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.set_xlabel(r"Feature $x_1$", fontsize=10.5)
    ax2.set_ylabel(r"Feature $x_2$", fontsize=10.5)
    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=8.8)

    plt.tight_layout(w_pad=2.4)
    save_path = os.path.join(out_dir, "fig3_2_oblique_geometry.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


def generate_fig3_3_chromosome_dna():
    """Generates Figure: 0-Based SoA Tree Topology and Chromosome Encoding Schema."""
    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=300)
    ax.set_facecolor(PALETTE["white"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Panel Headers
    ax.text(
        0.305, 0.935, "(a) 0-Based Binary Tree Topology & Analytic Leaves",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.805, 0.935, "(b) Evolved SoA Chromosome Vector",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.805, 0.878, r"$\mathbf{C} = [\mathbf{g}_0, \mathbf{g}_1, \mathbf{g}_2]$ (Capacity $K = 2^D - 1$)",
        ha="center", va="center", fontsize=9.8, color=PALETTE["slate"]
    )

    # Light vertical divider between (a) and (b)
    ax.plot([0.620, 0.620], [0.06, 0.96], color=PALETTE["grid"], lw=1.0, ls="--")

    # --- Draw Tree Topology on Left (0-based BFS indices: 0, 1, 2; leaves 3, 4, 5, 6) ---
    node0 = patches.FancyBboxPatch(
        (0.195, 0.72), 0.22, 0.135, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.2
    )
    ax.add_patch(node0)
    ax.text(
        0.305, 0.788, "Node 0 (Root)\n" + r"$\mathbf{w}_0^T \mathbf{x} \geq \theta_0$",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=PALETTE["navy"], linespacing=1.35
    )

    node1 = patches.FancyBboxPatch(
        (0.050, 0.43), 0.20, 0.13, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.2
    )
    ax.add_patch(node1)
    ax.text(
        0.150, 0.495, "Node 1\n" + r"$\mathbf{w}_1^T \mathbf{x} \geq \theta_1$",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["navy"], linespacing=1.35
    )

    node2 = patches.FancyBboxPatch(
        (0.360, 0.43), 0.20, 0.13, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.2
    )
    ax.add_patch(node2)
    ax.text(
        0.460, 0.495, "Node 2\n" + r"$\mathbf{w}_2^T \mathbf{x} \geq \theta_2$",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["navy"], linespacing=1.35
    )

    # Edges Root -> Children
    ax.plot([0.250, 0.150], [0.706, 0.574], color=PALETTE["navy"], lw=1.35)
    ax.plot([0.360, 0.460], [0.706, 0.574], color=PALETTE["navy"], lw=1.35)

    # Leaves (Slots 3, 4, 5, 6 in SoA BFS indexing)
    leaf_coords = [(0.015, 0.12), (0.168, 0.12), (0.325, 0.12), (0.478, 0.12)]
    leaf_ids = [3, 4, 5, 6]
    for leaf_id, (lx, ly) in zip(leaf_ids, leaf_coords):
        leaf_patch = patches.FancyBboxPatch(
            (lx, ly), 0.115, 0.145, boxstyle="round,pad=0.010",
            ec=PALETTE["teal"], fc=PALETTE["teal_light"], lw=1.1
        )
        ax.add_patch(leaf_patch)
        ax.text(
            lx + 0.0575, ly + 0.0725,
            f"Leaf {leaf_id}\n" + r"$w_{" + str(leaf_id) + r"}^* = -\frac{G_" + str(leaf_id) + r"}{H_" + str(leaf_id) + r"+\lambda}$",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color="#0E5A4A", linespacing=1.35
        )

    ax.plot([0.115, 0.0725], [0.416, 0.278], color=PALETTE["teal"], lw=1.25, ls="--")
    ax.plot([0.185, 0.2255], [0.416, 0.278], color=PALETTE["teal"], lw=1.25, ls="--")
    ax.plot([0.425, 0.3825], [0.416, 0.278], color=PALETTE["teal"], lw=1.25, ls="--")
    ax.plot([0.495, 0.5355], [0.416, 0.278], color=PALETTE["teal"], lw=1.25, ls="--")

    # --- Draw Chromosome Array on Right ---
    genes = [
        ("Gene 0 (Encodes Node 0)", r"$\mathbf{g}_0 = (f_{0,1}, f_{0,2}, \phi_0, \theta_0, b_{0,\mathrm{nan}}, \alpha_0)$", 0.66),
        ("Gene 1 (Encodes Node 1)", r"$\mathbf{g}_1 = (f_{1,1}, f_{1,2}, \phi_1, \theta_1, b_{1,\mathrm{nan}}, \alpha_1)$", 0.45),
        ("Gene 2 (Encodes Node 2)", r"$\mathbf{g}_2 = (f_{2,1}, f_{2,2}, \phi_2, \theta_2, b_{2,\mathrm{nan}}, \alpha_2)$", 0.24),
    ]

    for g_title, g_math, gy in genes:
        gene_box = patches.FancyBboxPatch(
            (0.648, gy), 0.315, 0.145, boxstyle="round,pad=0.011",
            ec=PALETTE["charcoal"], fc=PALETTE["white"], lw=1.1
        )
        ax.add_patch(gene_box)
        ax.text(
            0.8055, gy + 0.102, g_title, ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=PALETTE["charcoal"]
        )
        ax.text(
            0.8055, gy + 0.044, g_math, ha="center", va="center",
            fontsize=9.8, color=PALETTE["navy"]
        )

    # Brief unobtrusive italic footnote below genes
    ax.text(
        0.8055, 0.135,
        r"Sentinel $f_{k,1} = -1$ triggers early leaf termination;" + "\n" +
        r"terminal leaf weights $w_j^*$ are excluded from evolution.",
        ha="center", va="center", fontsize=8.8, style="italic", color=PALETTE["slate"], linespacing=1.45
    )

    save_path = os.path.join(out_dir, "fig3_3_chromosome_dna.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


def generate_fig3_4_taylor_parabola():
    """Generates Figure: 2nd-Order Taylor Approximation and Analytic Leaf Optimization."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    # ---- Panel (a): True Logistic Loss vs 1st-Order vs 2nd-Order Taylor ----
    ax1 = axes[0]
    ax1.set_facecolor(PALETTE["white"])
    despine(ax1)

    y_hat_0 = -0.5
    dw = np.linspace(-2.0, 2.5, 250)
    y_hat = y_hat_0 + dw

    true_loss = np.log(1.0 + np.exp(-y_hat))
    l0 = np.log(1.0 + np.exp(-y_hat_0))
    p0 = 1.0 / (1.0 + np.exp(-y_hat_0))
    g_i = p0 - 1.0
    h_i = p0 * (1.0 - p0)

    first_order = l0 + g_i * dw
    second_order = l0 + g_i * dw + 0.5 * h_i * (dw ** 2)

    ax1.plot(dw, true_loss, color=PALETTE["charcoal"], lw=2.2, ls="-",
             label=r"True Loss $l(y_i, \hat{y}_i^{(m-1)} + f_m)$")
    ax1.plot(dw, first_order, color=PALETTE["crimson"], lw=1.8, ls="--",
             label=r"1st-Order Linear ($g_i f_m$)")
    ax1.plot(dw, second_order, color=PALETTE["navy"], lw=2.1, ls="-.",
             label=r"2nd-Order Taylor ($g_i f_m + \frac{1}{2}h_i f_m^2$)")

    ax1.scatter([0.0], [l0], color=PALETTE["crimson"], s=65, zorder=5,
                label=r"Expansion Point ($f_m=0$)")
    ax1.axvline(0.0, color=PALETTE["slate"], ls=":", lw=1.0)

    ax1.set_title("(a) Local 2nd-Order Taylor Approximation", fontsize=11.0, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Tree Prediction Step $f_m(\mathbf{x}_i)$", fontsize=10.5)
    ax1.set_ylabel("Pointwise Loss Value", fontsize=10.5)
    ax1.set_xlim(-1.8, 2.3)
    ax1.set_ylim(0.0, 2.25)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.8)

    # ---- Panel (b): Leaf-Level Quadratic Surrogate & Closed-Form Minimum w_j^* ----
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["white"])
    despine(ax2)

    G_j = -12.0
    H_j = 8.0
    w = np.linspace(-0.5, 2.5, 250)

    configs = [
        (0.0, PALETTE["teal"], "-", r"Unregularized ($\lambda = 0 \Rightarrow w_j^* = 1.50$)"),
        (4.0, PALETTE["navy"], "--", r"Moderate $L_2$ ($\lambda = 4 \Rightarrow w_j^* = 1.00$)"),
        (12.0, PALETTE["ochre"], "-.", r"Strong $L_2$ ($\lambda = 12 \Rightarrow w_j^* = 0.60$)"),
    ]

    for lam, col, ls, lbl in configs:
        surrogate = G_j * w + 0.5 * (H_j + lam) * (w ** 2)
        w_opt = -G_j / (H_j + lam)
        min_val = G_j * w_opt + 0.5 * (H_j + lam) * (w_opt ** 2)
        ax2.plot(w, surrogate, color=col, lw=2.1, ls=ls, label=lbl)
        ax2.scatter([w_opt], [min_val], color=col, s=60, zorder=5)
        ax2.plot([w_opt, w_opt], [-10, min_val], color=col, ls=":", lw=1.1, alpha=0.85)

    ax2.axhline(0.0, color=PALETTE["slate"], ls=":", lw=1.0)
    ax2.text(
        1.42, -8.35, r"Closed-Form Minimum:" + "\n" + r"$w_j^* = -\frac{G_j}{H_j + \lambda}$",
        fontsize=10.2, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["white"], ec=PALETTE["navy"], lw=0.9, alpha=0.96)
    )

    ax2.set_title(r"(b) Analytic Leaf Optimization & $L_2$ Shrinkage", fontsize=11.0, fontweight="bold", pad=10)
    ax2.set_xlabel(r"Candidate Leaf Weight $w_j$", fontsize=10.5)
    ax2.set_ylabel(r"Leaf Objective $G_j w_j + \frac{1}{2}(H_j + \lambda)w_j^2$", fontsize=10.5)
    ax2.set_xlim(-0.4, 2.4)
    ax2.set_ylim(-10.0, 5.2)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.8)

    plt.tight_layout(w_pad=2.4)
    save_path = os.path.join(out_dir, "fig3_4_taylor_parabola.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


if __name__ == "__main__":
    generate_fig3_1_workflow()
    generate_fig3_2_oblique_geometry()
    generate_fig3_3_chromosome_dna()
    generate_fig3_4_taylor_parabola()
    print("\nAll 4 thesis methodology figures successfully generated!")
