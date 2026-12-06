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
out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thesis", "figures"))
os.makedirs(out_dir, exist_ok=True)


def generate_fig3_1_workflow():
    """Generates Figure: Complete Five-Stage Architectural Flowchart of GenBoost."""
    fig, ax = plt.subplots(figsize=(14.0, 7.8), dpi=300)
    ax.set_facecolor(PALETTE["white"])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.96)
    ax.axis("off")

    # Outer Boosting Box
    outer_box = patches.FancyBboxPatch(
        (0.02, 0.11), 0.96, 0.82, boxstyle="round,pad=0.012",
        ec=PALETTE["slate"], fc="#FAFBFC", lw=1.4, ls="--"
    )
    ax.add_patch(outer_box)
    ax.text(
        0.042, 0.908, r"Boosting Round $m \in \{1, \dots, M\}$",
        fontsize=12.0, fontweight="bold", va="center", color=PALETTE["charcoal"]
    )

    # Stage 1: Loss & Residuals (Top Left)
    s1 = patches.FancyBboxPatch(
        (0.11, 0.70), 0.275, 0.16, boxstyle="round,pad=0.012",
        ec=PALETTE["charcoal"], fc=PALETTE["white"], lw=1.2
    )
    ax.add_patch(s1)
    ax.text(
        0.2475, 0.825, "1. Loss & Residuals", ha="center", va="center",
        fontsize=11.5, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.2475, 0.750,
        r"$g_i = \partial l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i$" + "\n" +
        r"$h_i = \partial^2 l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i^2$",
        ha="center", va="center", fontsize=10.5, color=PALETTE["charcoal"], linespacing=1.45
    )

    # Stage 2: Population Initialization (Top Right)
    s2 = patches.FancyBboxPatch(
        (0.455, 0.70), 0.34, 0.16, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.2
    )
    ax.add_patch(s2)
    ax.text(
        0.625, 0.825, "2. Population Initialization", ha="center", va="center",
        fontsize=11.5, fontweight="bold", color=PALETTE["navy"]
    )
    ax.text(
        0.625, 0.750,
        r"$\mathcal{P}_0 = \{\mathbf{C}_1, \dots, \mathbf{C}_{N_p}\}$" + "\n" +
        r"Mixed-Depth SoA Oblique Chromosomes",
        ha="center", va="center", fontsize=10.3, color=PALETTE["charcoal"], linespacing=1.45
    )

    # Arrow Stage 1 -> Stage 2
    ax.annotate(
        "", xy=(0.437, 0.78), xytext=(0.401, 0.78),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.6, color=PALETTE["navy"])
    )

    # Stage 3: Evolutionary Loop Box (Inner Loop on Right)
    ga_box = patches.FancyBboxPatch(
        (0.435, 0.14), 0.525, 0.495, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc="#F4F8FB", lw=1.35
    )
    ax.add_patch(ga_box)
    ax.text(
        0.6975, 0.610, r"3. Evolutionary Generations ($t = 1, \dots, G_{\max}$)",
        fontsize=11.6, fontweight="bold", color=PALETTE["navy"], ha="center", va="center"
    )

    # Arrow Stage 2 -> Stage 3
    ax.annotate(
        "", xy=(0.625, 0.650), xytext=(0.625, 0.686),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.6, color=PALETTE["navy"])
    )

    # Inside GA: Leaf Aggregates
    g1 = patches.FancyBboxPatch(
        (0.452, 0.415), 0.220, 0.155, boxstyle="round,pad=0.010",
        ec=PALETTE["teal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(g1)
    ax.text(
        0.562, 0.538, "Leaf Aggregates", ha="center", va="center",
        fontsize=10.8, fontweight="bold", color=PALETTE["teal"]
    )
    ax.text(
        0.562, 0.464,
        r"$G_j = \sum_{i \in I_j} g_i, \; H_j = \sum_{i \in I_j} h_i$" + "\n" +
        r"$w_j^* = -\frac{G_j}{H_j + \lambda}$",
        ha="center", va="center", fontsize=10.0, color=PALETTE["charcoal"], linespacing=1.75
    )

    # Inside GA: Taylor Fitness
    g2 = patches.FancyBboxPatch(
        (0.718, 0.415), 0.226, 0.155, boxstyle="round,pad=0.010",
        ec=PALETTE["teal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(g2)
    ax.text(
        0.831, 0.538, "Taylor Fitness (Gain)", ha="center", va="center",
        fontsize=10.8, fontweight="bold", color=PALETTE["teal"]
    )
    ax.text(
        0.831, 0.464,
        r"$\mathrm{Fitness}(\mathbf{C}) = \frac{1}{2}\sum_{j} \frac{G_j^2}{H_j+\lambda} - \gamma |\mathcal{T}_{\mathrm{reach}}|$",
        ha="center", va="center", fontsize=9.4, color=PALETTE["charcoal"]
    )

    # Arrow g1 -> g2
    ax.annotate(
        "", xy=(0.706, 0.492), xytext=(0.684, 0.492),
        arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.25", lw=1.5, color=PALETTE["teal"])
    )

    # Inside GA: Genetic Operators
    g3 = patches.FancyBboxPatch(
        (0.455, 0.165), 0.488, 0.185, boxstyle="round,pad=0.010",
        ec=PALETTE["charcoal"], fc=PALETTE["white"], lw=1.15
    )
    ax.add_patch(g3)
    ax.text(
        0.699, 0.322, "Genetic Operators & Reproduction", ha="center", va="center",
        fontsize=10.8, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.699, 0.232,
        "• Elitism: Preserve Best-Found $\\mathbf{C}_{\\mathrm{best}}^{(t)}$\n"
        "• Tournament Selection ($k_{\\mathrm{tour}}$) & Subtree Crossover\n"
        "• Perturb $(\\phi_k', \\theta_k', \\alpha_k')$, Toggle, NaN Flip, Split/Prune",
        ha="center", va="center", fontsize=9.6, color=PALETTE["charcoal"], linespacing=1.45
    )

    # Arrows inside GA loop (g2 -> g3 -> g1)
    ax.annotate(
        "", xy=(0.79, 0.362), xytext=(0.83, 0.403),
        arrowprops=dict(arrowstyle="->,head_width=0.26,head_length=0.26", lw=1.4, color=PALETTE["navy"])
    )
    ax.annotate(
        "", xy=(0.562, 0.403), xytext=(0.60, 0.362),
        arrowprops=dict(arrowstyle="->,head_width=0.26,head_length=0.26", lw=1.4, color=PALETTE["navy"])
    )

    # Labeled Arrow Stage 3 -> Stage 4 (with clean clearance)
    s4 = patches.FancyBboxPatch(
        (0.095, 0.425), 0.235, 0.17, boxstyle="round,pad=0.012",
        ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.2
    )
    ax.add_patch(s4)
    ax.text(
        0.2125, 0.558, "4. Best-Found Weak Tree", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=PALETTE["navy"]
    )
    ax.text(
        0.2125, 0.478,
        "Decode Best-Found $\\mathbf{C}_{\\mathrm{best}}$\n"
        "Assign Optimal Weights $w_j^*$\n"
        "Construct Weak Learner $f_m(\\mathbf{x})$",
        ha="center", va="center", fontsize=9.8, color=PALETTE["charcoal"], linespacing=1.40
    )

    ax.annotate(
        "", xy=(0.342, 0.510), xytext=(0.422, 0.510),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.6, color=PALETTE["navy"])
    )
    ax.text(
        0.380, 0.585, "Genetic search\ncompleted ($t = G_{\\max}$)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["white"], ec=PALETTE["navy"], lw=0.8)
    )

    # Stage 5: Ensemble Update with Shrinkage (Bottom Left)
    s5 = patches.FancyBboxPatch(
        (0.095, 0.19), 0.235, 0.16, boxstyle="round,pad=0.012",
        ec=PALETTE["charcoal"], fc=PALETTE["white"], lw=1.2
    )
    ax.add_patch(s5)
    ax.text(
        0.2125, 0.315, "5. Ensemble Update", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=PALETTE["charcoal"]
    )
    ax.text(
        0.2125, 0.242,
        r"$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \, f_m(\mathbf{x})$" + "\n" +
        r"Shrinkage Factor $\eta \in (0, 1]$",
        ha="center", va="center", fontsize=9.8, color=PALETTE["charcoal"], linespacing=1.42
    )

    # Arrow Stage 4 -> Stage 5
    ax.annotate(
        "", xy=(0.2125, 0.365), xytext=(0.2125, 0.412),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.6, color=PALETTE["navy"])
    )

    # Termination Decision Box & Exits below Stage 5
    stop_box = patches.FancyBboxPatch(
        (0.105, 0.018), 0.215, 0.072, boxstyle="round,pad=0.010",
        ec=PALETTE["ochre"], fc="#FFFBEB", lw=1.25
    )
    ax.add_patch(stop_box)
    ax.text(
        0.2125, 0.054,
        "Training Complete?\n($m = M$ or early stop)",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["charcoal"]
    )
    # Arrow Stage 5 -> Decision Box
    ax.annotate(
        "", xy=(0.2125, 0.104), xytext=(0.2125, 0.175),
        arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.28", lw=1.5, color=PALETTE["charcoal"])
    )

    # No -> Loop Back to Stage 1
    ax.plot([0.092, 0.054, 0.054], [0.054, 0.054, 0.780], color=PALETTE["crimson"], lw=1.7, ls="-.")
    ax.annotate(
        "", xy=(0.095, 0.780), xytext=(0.054, 0.780),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=1.7, color=PALETTE["crimson"])
    )
    ax.text(
        0.040, 0.420, r"No: Continue Boosting ($m \leftarrow m+1$)",
        rotation=90, ha="center", va="center", fontsize=10.2, fontweight="bold", color=PALETTE["crimson"]
    )

    # Yes -> Final Model Box
    final_box = patches.FancyBboxPatch(
        (0.455, 0.018), 0.34, 0.072, boxstyle="round,pad=0.010",
        ec=PALETTE["teal"], fc=PALETTE["teal_light"], lw=1.4
    )
    ax.add_patch(final_box)
    ax.text(
        0.625, 0.054,
        r"Final Ensemble Model $\hat{y}^{(M)}(\mathbf{x})$",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0E5A4A"
    )
    ax.annotate(
        "", xy=(0.440, 0.054), xytext=(0.334, 0.054),
        arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.28", lw=1.7, color=PALETTE["teal"])
    )
    ax.text(
        0.387, 0.073, "Yes", ha="center", va="bottom",
        fontsize=9.6, fontweight="bold", color=PALETTE["teal"]
    )

    save_path = os.path.join(out_dir, "fig3_1_workflow.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


def generate_fig3_2_oblique_geometry():
    """Generates Figure: Axis-Aligned Staircase vs Bivariate Oblique Hyperplane (2x1 vertical layout)."""
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 8.6), dpi=300, sharex=True)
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
        x1_c0, x2_c0, c=PALETTE["crimson"], marker="o", s=40, alpha=0.84,
        edgecolors="white", linewidths=0.45, label="Class 0 ($y=0$)"
    )
    ax1.scatter(
        x1_c1, x2_c1, c=PALETTE["teal"], marker="^", s=44, alpha=0.84,
        edgecolors="white", linewidths=0.45, label="Class 1 ($y=1$)"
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
        ax1.plot(seg_x, seg_y, color=PALETTE["charcoal"], linestyle="--", linewidth=2.2, label=lbl)

    ax1.set_title(r"(a) Axis-Aligned Tree (Staircase, $D \geq 5$, 6 Leaves)", fontsize=11.6, fontweight="bold", pad=10)
    ax1.set_ylabel(r"Feature $x_2$", fontsize=11.0)
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-2.5, 2.5)
    ax1.tick_params(labelsize=10.2)
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=9.8)

    # ------------------ (b) Bivariate Oblique (GenBoost) ------------------
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["white"])
    ax2.scatter(
        x1_c0, x2_c0, c=PALETTE["crimson"], marker="o", s=40, alpha=0.84,
        edgecolors="white", linewidths=0.45, label="Class 0 ($y=0$)"
    )
    ax2.scatter(
        x1_c1, x2_c1, c=PALETTE["teal"], marker="^", s=44, alpha=0.84,
        edgecolors="white", linewidths=0.45, label="Class 1 ($y=1$)"
    )

    x_vals = np.linspace(-2.5, 2.5, 100)
    y_vals = -0.8 * x_vals
    ax2.plot(
        x_vals, y_vals, color=PALETTE["navy"], linewidth=2.4,
        label=r"Oblique Hyperplane: $\mathbf{w}^T \mathbf{x} = \theta$"
    )

    w_vec = [0.8 / np.sqrt(0.8**2 + 1.0**2), 1.0 / np.sqrt(0.8**2 + 1.0**2)]
    ax2.quiver(
        0.0, 0.0, w_vec[0], w_vec[1], angles="xy", scale_units="xy", scale=1.05,
        color=PALETTE["crimson"], width=0.015, label=r"Unit Normal $\mathbf{w} \in S^1$ ($\|\mathbf{w}\|_2=1$)"
    )

    ax2.text(
        0.65, 0.72, r"$\phi \approx 51.3^\circ$" + "\n" + r"$\mathbf{w}=[\cos\phi, \sin\phi]^T$",
        fontsize=10.2, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["white"], ec=PALETTE["navy"], lw=1.0, alpha=0.96)
    )

    ax2.set_title(r"(b) GenBoost Bivariate Oblique Split ($D = 1$, 2 Leaves)", fontsize=11.6, fontweight="bold", pad=10)
    ax2.set_xlabel(r"Feature $x_1$", fontsize=11.0)
    ax2.set_ylabel(r"Feature $x_2$", fontsize=11.0)
    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.tick_params(labelsize=10.2)
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=9.8)

    plt.tight_layout(h_pad=2.0)
    save_path = os.path.join(out_dir, "fig3_2_oblique_geometry.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


def generate_fig3_3_chromosome_dna():
    """Generates Figure: 2x1 SoA Encoding & Sentinel Early Branch Termination Diagram."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 9.0), dpi=300,
                                   gridspec_kw={"height_ratios": [1.22, 1.0]})
    for ax in (ax1, ax2):
        ax.set_facecolor(PALETTE["white"])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---- Panel (a): Tree Topology with Early Branch Termination ----
    ax1.text(
        0.50, 0.948,
        r"(a) 0-Based Binary Heap Topology Showing Early Termination ($f_{2,1} = -1$)",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color=PALETTE["charcoal"]
    )

    # Node 0 (Root)
    ax1.add_patch(patches.FancyBboxPatch((0.35, 0.72), 0.30, 0.145, boxstyle="round,pad=0.012",
                                         ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.3))
    ax1.text(0.50, 0.792, "Node 0 (Root)\n" + r"$\mathbf{w}_0^T \mathbf{x} \geq \theta_0$",
             ha="center", va="center", fontsize=10.4, fontweight="bold", color=PALETTE["navy"], linespacing=1.35)

    # Node 1 (Active Oblique Split)
    ax1.add_patch(patches.FancyBboxPatch((0.06, 0.42), 0.36, 0.145, boxstyle="round,pad=0.012",
                                         ec=PALETTE["navy"], fc=PALETTE["white"], lw=1.3))
    ax1.text(0.24, 0.492, "Node 1 (Active Split)\n" + r"$\mathbf{w}_1^T \mathbf{x} \geq \theta_1$",
             ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["navy"], linespacing=1.35)

    # Node 2 (Early Terminated Leaf via sentinel f_{2,1} = -1)
    ax1.add_patch(patches.FancyBboxPatch((0.55, 0.42), 0.40, 0.145, boxstyle="round,pad=0.012",
                                         ec=PALETTE["teal"], fc=PALETTE["teal_light"], lw=1.5))
    ax1.text(0.75, 0.492,
             "Slot 2: Early Leaf ($f_{2,1} = -1$)\n" + r"$w_2^* = -G_2 / (H_2+\lambda)$",
             ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0E5A4A", linespacing=1.38)

    # Edges Root -> Node 1, Node 2
    ax1.plot([0.42, 0.24], [0.706, 0.578], color=PALETTE["navy"], lw=1.5)
    ax1.plot([0.58, 0.75], [0.706, 0.578], color=PALETTE["teal"], lw=1.5)

    # Leaves under Node 1 (Slots 3, 4)
    for lid, lx in [(3, 0.03), (4, 0.26)]:
        ax1.add_patch(patches.FancyBboxPatch((lx, 0.10), 0.20, 0.165, boxstyle="round,pad=0.010",
                                             ec=PALETTE["teal"], fc=PALETTE["teal_light"], lw=1.2))
        ax1.text(lx + 0.10, 0.182,
                 f"Leaf {lid}\n" + r"$w_{" + str(lid) + r"}^* = -\frac{G_" + str(lid) + r"}{H_" + str(lid) + r"+\lambda}$",
                 ha="center", va="center", fontsize=9.4, fontweight="bold", color="#0E5A4A", linespacing=1.35)
    ax1.plot([0.19, 0.13], [0.405, 0.280], color=PALETTE["teal"], lw=1.35, ls="--")
    ax1.plot([0.29, 0.36], [0.405, 0.280], color=PALETTE["teal"], lw=1.35, ls="--")

    # Inactive / Skipped Slots under Node 2 (Slots 5, 6)
    for sid, sx in [(5, 0.54), (6, 0.77)]:
        ax1.add_patch(patches.FancyBboxPatch((sx, 0.10), 0.19, 0.165, boxstyle="round,pad=0.010",
                                             ec=PALETTE["slate"], fc="#F1F5F9", lw=1.1, ls="--"))
        ax1.text(sx + 0.095, 0.182, f"Slot {sid}\n(Inactive /\nSkipped)",
                 ha="center", va="center", fontsize=9.2, color=PALETTE["slate"], style="italic", linespacing=1.25)
    ax1.plot([0.70, 0.635], [0.405, 0.280], color=PALETTE["slate"], lw=1.1, ls=":")
    ax1.plot([0.80, 0.865], [0.405, 0.280], color=PALETTE["slate"], lw=1.1, ls=":")

    # ---- Panel (b): Flat SoA Chromosome Vector ----
    ax2.text(
        0.50, 0.94,
        r"(b) Fixed-Capacity SoA Chromosome Vector $\mathbf{C} = [\mathbf{g}_0, \mathbf{g}_1, \mathbf{g}_2]$ ($K = 2^D - 1 = 3$)",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color=PALETTE["charcoal"]
    )

    genes = [
        ("Gene 0 (Root Node 0 — Active Oblique)",
         r"$\mathbf{g}_0 = (f_{0,1}, f_{0,2}, \phi_0, \theta_0, b_{0,\mathrm{nan}}, \alpha_0)$",
         0.68, PALETTE["navy"], PALETTE["white"]),
        ("Gene 1 (Internal Node 1 — Active Oblique)",
         r"$\mathbf{g}_1 = (f_{1,1}, f_{1,2}, \phi_1, \theta_1, b_{1,\mathrm{nan}}, \alpha_1)$",
         0.43, PALETTE["navy"], PALETTE["white"]),
        ("Gene 2 (Slot 2 — Early Leaf Termination Sentinel)",
         r"$\mathbf{g}_2 = (f_{2,1}=-1, f_{2,2}=-1, \phi_2, \theta_2, b_{2,\mathrm{nan}}, \alpha_2)$",
         0.18, PALETTE["teal"], PALETTE["teal_light"]),
    ]
    for g_title, g_math, gy, bd_col, bg_col in genes:
        ax2.add_patch(patches.FancyBboxPatch((0.05, gy), 0.90, 0.175, boxstyle="round,pad=0.011",
                                             ec=bd_col, fc=bg_col, lw=1.25))
        ax2.text(0.50, gy + 0.122, g_title, ha="center", va="center",
                 fontsize=10.2, fontweight="bold", color=PALETTE["charcoal"])
        ax2.text(0.50, gy + 0.052, g_math, ha="center", va="center",
                 fontsize=10.0, color=bd_col if bd_col != PALETTE["teal"] else "#0E5A4A")

    ax2.text(
        0.50, 0.055,
        r"Setting $f_{2,1}=-1$ stops routing at depth 1 (creating an asymmetric tree without pointer arrays); leaf weights $w_j^*$ are solved analytically.",
        ha="center", va="center", fontsize=9.0, style="italic", color=PALETTE["charcoal"]
    )

    plt.tight_layout(h_pad=1.6)
    save_path = os.path.join(out_dir, "fig3_3_chromosome_dna.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


def generate_fig3_4_taylor_parabola():
    """Generates Figure: 2nd-Order Taylor Approximation and Analytic Leaf Optimization (2x1 vertical)."""
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 8.6), dpi=300)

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

    ax1.plot(dw, true_loss, color=PALETTE["charcoal"], lw=2.3, ls="-",
             label=r"True Loss $l(y_i, \hat{y}_i^{(m-1)} + f_m)$")
    ax1.plot(dw, first_order, color=PALETTE["crimson"], lw=2.0, ls="--",
             label=r"1st-Order Linear ($g_i f_m$)")
    ax1.plot(dw, second_order, color=PALETTE["navy"], lw=2.2, ls="-.",
             label=r"2nd-Order Taylor ($g_i f_m + \frac{1}{2}h_i f_m^2$)")

    ax1.scatter([0.0], [l0], color=PALETTE["crimson"], s=70, zorder=5,
                label=r"Expansion Point ($f_m=0$)")
    ax1.axvline(0.0, color=PALETTE["slate"], ls=":", lw=1.1)

    ax1.set_title("(a) Local 2nd-Order Taylor Approximation", fontsize=11.6, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Tree Prediction Step $f_m(\mathbf{x}_i)$", fontsize=11.0)
    ax1.set_ylabel("Pointwise Loss Value", fontsize=11.0)
    ax1.set_xlim(-1.8, 2.3)
    ax1.set_ylim(0.0, 2.25)
    ax1.tick_params(labelsize=10.2)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=9.6)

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
        ax2.plot(w, surrogate, color=col, lw=2.2, ls=ls, label=lbl)
        ax2.scatter([w_opt], [min_val], color=col, s=65, zorder=5)
        ax2.plot([w_opt, w_opt], [-10, min_val], color=col, ls=":", lw=1.2, alpha=0.85)

    ax2.axhline(0.0, color=PALETTE["slate"], ls=":", lw=1.1)
    ax2.text(
        1.38, -8.25, r"Closed-Form Minimum:" + "\n" + r"$w_j^* = -\frac{G_j}{H_j + \lambda}$",
        fontsize=10.8, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["white"], ec=PALETTE["navy"], lw=1.0, alpha=0.96)
    )

    ax2.set_title(r"(b) Analytic Leaf Optimization & $L_2$ Shrinkage", fontsize=11.6, fontweight="bold", pad=10)
    ax2.set_xlabel(r"Candidate Leaf Weight $w_j$", fontsize=11.0)
    ax2.set_ylabel(r"Leaf Objective $G_j w_j + \frac{1}{2}(H_j + \lambda)w_j^2$", fontsize=11.0)
    ax2.set_xlim(-0.4, 2.4)
    ax2.set_ylim(-10.0, 5.2)
    ax2.tick_params(labelsize=10.2)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=9.6)

    plt.tight_layout(h_pad=2.2)
    save_path = os.path.join(out_dir, "fig3_4_taylor_parabola.png")
    save_pub_fig(fig, save_path, dpi=300)
    print(f"[OK] Generated: {save_path}")


if __name__ == "__main__":
    generate_fig3_1_workflow()
    generate_fig3_2_oblique_geometry()
    generate_fig3_3_chromosome_dna()
    generate_fig3_4_taylor_parabola()
    print("\nAll 4 thesis methodology figures successfully generated!")
