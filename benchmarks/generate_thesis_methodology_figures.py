"""
Generate Publication-Quality Figures for Thesis Chapter 3 (Methodology)
========================================================================
1. fig3_1_workflow.png        : Full architecture flowchart (Bilevel Boosting + GA)
2. fig3_2_oblique_geometry.png: Geometric comparison (Axis-aligned staircase vs Oblique cut)
3. fig3_3_chromosome_dna.png  : Tree topology & 0-based SoA chromosome encoding diagram
4. fig3_4_taylor_parabola.png : 2nd-Order Taylor quadratic approximation & L2 leaf regularization
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Output directory
out_dir = r"d:\Yedek\evoboost\thesis\figures"
os.makedirs(out_dir, exist_ok=True)

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#64748b'
plt.rcParams['axes.linewidth'] = 1.1


def generate_fig3_1_workflow():
    """Generates Figure: Complete Five-Stage Architectural Flowchart of EvoBoost."""
    fig, ax = plt.subplots(figsize=(14.5, 8.2), dpi=300)
    ax.set_facecolor('#ffffff')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Title
    ax.text(0.5, 0.965, "Overall Architectural Workflow of EvoBoost",
            fontsize=16, fontweight='bold', ha='center', va='center', color='#0f172a')
    ax.text(0.5, 0.923, "Sequential Boosting Loop with Inner Evolutionary Tree Search & Closed-Form Leaf Optimization",
            fontsize=11.5, ha='center', va='center', color='#475569')

    # Outer Boosting Box
    outer_box = patches.FancyBboxPatch((0.02, 0.03), 0.96, 0.855, boxstyle="round,pad=0.014",
                                       ec="#0284c7", fc="#f0f9ff", lw=2.2, ls="--")
    ax.add_patch(outer_box)
    ax.text(0.045, 0.862, r"Boosting Round $m \in \{1, \dots, M\}$",
            fontsize=12.5, fontweight='bold', va='center', color='#0369a1')

    # Stage 1: Loss & Residuals (Top Left)
    s1 = patches.FancyBboxPatch((0.095, 0.675), 0.275, 0.145, boxstyle="round,pad=0.014",
                                ec="#475569", fc="#ffffff", lw=2.0)
    ax.add_patch(s1)
    ax.text(0.2325, 0.788, "1. Loss & Residuals", ha='center', va='center',
            fontsize=12, fontweight='bold', color='#0f172a')
    ax.text(0.2325, 0.722, r"$g_i = \partial l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i$" + "\n" +
                           r"$h_i = \partial^2 l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i^2$",
            ha='center', va='center', fontsize=10.8, color='#1e293b')

    # Stage 2: Population Initialization (Top Right)
    s2 = patches.FancyBboxPatch((0.435, 0.675), 0.34, 0.145, boxstyle="round,pad=0.014",
                                ec="#7c3aed", fc="#f5f3ff", lw=2.0)
    ax.add_patch(s2)
    ax.text(0.605, 0.788, "2. Population Initialization", ha='center', va='center',
            fontsize=12, fontweight='bold', color='#5b21b6')
    ax.text(0.605, 0.722, r"$\mathcal{P}_0 = \{\mathbf{C}_1, \dots, \mathbf{C}_{N_p}\}$" + "\n" +
                          r"Mixed-Depth SoA Oblique Chromosomes",
            ha='center', va='center', fontsize=10.5, color='#4c1d95')

    # Arrow Stage 1 -> Stage 2
    ax.annotate("", xy=(0.418, 0.748), xytext=(0.385, 0.748),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.3, color="#0369a1"))

    # Stage 3: Evolutionary Loop Box (Inner Loop on Right)
    ga_box = patches.FancyBboxPatch((0.415, 0.08), 0.545, 0.525, boxstyle="round,pad=0.014",
                                    ec="#7c3aed", fc="#faf5ff", lw=2.2)
    ax.add_patch(ga_box)
    ax.text(0.6875, 0.578, r"3. Evolutionary Generations ($t = 1, \dots, G_{\max}$)",
            fontsize=12, fontweight='bold', color='#6d28d9', ha='center', va='center')

    # Arrow Stage 2 -> Stage 3
    ax.annotate("", xy=(0.605, 0.622), xytext=(0.605, 0.660),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.3, color="#7c3aed"))

    # Inside GA: Leaf Aggregates
    g1 = patches.FancyBboxPatch((0.432, 0.375), 0.228, 0.16, boxstyle="round,pad=0.012",
                                ec="#059669", fc="#ecfdf5", lw=1.8)
    ax.add_patch(g1)
    ax.text(0.546, 0.502, "Leaf Aggregates", ha='center', va='center',
            fontsize=11.2, fontweight='bold', color='#065f46')
    ax.text(0.546, 0.428, r"$G_j = \sum_{i \in I_j} g_i, \; H_j = \sum_{i \in I_j} h_i$" + "\n" +
                          r"$w_j^* = -\frac{G_j}{H_j + \lambda}$",
            ha='center', va='center', fontsize=10.5, color='#047857')

    # Inside GA: Taylor Fitness
    g2 = patches.FancyBboxPatch((0.712, 0.375), 0.230, 0.16, boxstyle="round,pad=0.012",
                                ec="#059669", fc="#ecfdf5", lw=1.8)
    ax.add_patch(g2)
    ax.text(0.827, 0.502, "Taylor Fitness (Gain)", ha='center', va='center',
            fontsize=11.2, fontweight='bold', color='#065f46')
    ax.text(0.827, 0.428, r"$\mathrm{Fitness}(\mathbf{C}) = \frac{1}{2}\sum_{j} \frac{G_j^2}{H_j+\lambda} - \gamma |\mathcal{T}_{\mathrm{reach}}|$",
            ha='center', va='center', fontsize=9.6, color='#047857')

    # Arrow g1 -> g2 (clean gap between 0.672 and 0.700)
    ax.annotate("", xy=(0.698, 0.455), xytext=(0.674, 0.455),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.28", lw=2.2, color="#059669"))

    # Inside GA: Genetic Operators
    g3 = patches.FancyBboxPatch((0.435, 0.105), 0.505, 0.195, boxstyle="round,pad=0.012",
                                ec="#7c3aed", fc="#ffffff", lw=1.8)
    ax.add_patch(g3)
    ax.text(0.6875, 0.270, "Genetic Operators & Reproduction", ha='center', va='center',
            fontsize=11.2, fontweight='bold', color='#5b21b6')
    ax.text(0.6875, 0.180,
            "• Elitism: Preserve Best Chromosome $\\mathbf{C}^*$\n"
            "• Tournament Selection ($k_{\\mathrm{tour}}$) & Subtree Crossover\n"
            "• Gaussian Angles/Thresholds ($\\phi_k', \\theta_k'$), Toggle, NaN Flip, Split/Prune",
            ha='center', va='center', fontsize=9.8, color='#4c1d95', linespacing=1.45)

    # Arrows inside GA loop (g2 -> g3 -> g1)
    ax.annotate("", xy=(0.78, 0.314), xytext=(0.8225, 0.362),
                arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.28", lw=1.9, color="#7c3aed"))
    ax.annotate("", xy=(0.555, 0.362), xytext=(0.595, 0.314),
                arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.28", lw=1.9, color="#7c3aed"))

    # Stage 4: Optimal Weak Tree (Middle Left)
    s4 = patches.FancyBboxPatch((0.095, 0.365), 0.275, 0.175, boxstyle="round,pad=0.014",
                                ec="#0284c7", fc="#ffffff", lw=2.0)
    ax.add_patch(s4)
    ax.text(0.2325, 0.505, "4. Optimal Weak Tree", ha='center', va='center',
            fontsize=12, fontweight='bold', color='#0369a1')
    ax.text(0.2325, 0.422, "Decode Elite $\\mathbf{C}^*$\n"
                           "Assign Analytical Weights $w_j^*$\n"
                           "Construct Weak Learner $f_m(\\mathbf{x})$",
            ha='center', va='center', fontsize=10.3, color='#0f172a', linespacing=1.4)

    # Arrow Stage 3 (GA Box left edge) -> Stage 4 (Right edge)
    ax.annotate("", xy=(0.384, 0.452), xytext=(0.402, 0.452),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.3, color="#0284c7"))

    # Stage 5: Ensemble Update with Shrinkage (Bottom Left)
    s5 = patches.FancyBboxPatch((0.095, 0.095), 0.275, 0.17, boxstyle="round,pad=0.014",
                                ec="#0284c7", fc="#ffffff", lw=2.0)
    ax.add_patch(s5)
    ax.text(0.2325, 0.230, "5. Ensemble Update", ha='center', va='center',
            fontsize=12, fontweight='bold', color='#0369a1')
    ax.text(0.2325, 0.152, r"$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot f_m(\mathbf{x})$" + "\n" +
                           r"Shrinkage Factor $\eta \in (0, 1]$",
            ha='center', va='center', fontsize=10.3, color='#0f172a', linespacing=1.45)

    # Arrow Stage 4 -> Stage 5
    ax.annotate("", xy=(0.2325, 0.280), xytext=(0.2325, 0.350),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.3, color="#0284c7"))

    # Loop back arrow from Stage 5 left side up to Stage 1 left side
    ax.plot([0.080, 0.052, 0.052], [0.18, 0.18, 0.748], color="#dc2626", lw=2.3, ls="-.")
    ax.annotate("", xy=(0.082, 0.748), xytext=(0.052, 0.748),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.3, color="#dc2626"))
    ax.text(0.038, 0.464, r"Next Iteration ($m \leftarrow m+1$)",
            rotation=90, ha='center', va='center', fontsize=10.8, fontweight='bold', color='#dc2626')

    plt.tight_layout(pad=0.2)
    save_path = os.path.join(out_dir, "fig3_1_workflow.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[OK] Generated: {save_path}")


def generate_fig3_2_oblique_geometry():
    """Generates Figure: Axis-Aligned Staircase vs Bivariate Oblique Hyperplane."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300)
    np.random.seed(42)

    n = 120
    x1_c0 = np.random.uniform(-2.2, 1.2, n)
    x2_c0 = -0.8 * x1_c0 - 0.7 + np.random.normal(0, 0.35, n)

    x1_c1 = np.random.uniform(-1.2, 2.2, n)
    x2_c1 = -0.8 * x1_c1 + 0.7 + np.random.normal(0, 0.35, n)

    # ------------------ (a) Axis-Aligned Tree ------------------
    ax1 = axes[0]
    ax1.set_facecolor('#f8fafc')
    ax1.scatter(x1_c0, x2_c0, c='#ef4444', s=38, alpha=0.85, edgecolors='none', label='Class 0 ($y=0$)')
    ax1.scatter(x1_c1, x2_c1, c='#10b981', s=38, alpha=0.85, edgecolors='none', label='Class 1 ($y=1$)')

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
        lbl = 'Orthogonal Splits ($x_k \\leq \\theta$)' if idx == 0 else None
        ax1.plot(seg_x, seg_y, color='#dc2626', linestyle='--', linewidth=2.6, label=lbl)

    ax1.set_title('(a) Axis-Aligned Tree (XGBoost / LightGBM)\nStaircase Effect ($D \\geq 5$, 6 Leaves)',
                  fontsize=12.5, fontweight='bold', pad=12, color='#0f172a')
    ax1.set_xlabel('Feature $x_1$', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Feature $x_2$', fontsize=12, fontweight='bold')
    ax1.tick_params(labelsize=11)
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-2.5, 2.5)
    ax1.grid(True, linestyle=':', alpha=0.55, color='#cbd5e1')
    ax1.legend(loc='lower left', framealpha=0.95, fontsize=10.5)

    # ------------------ (b) Bivariate Oblique (EvoBoost) ------------------
    ax2 = axes[1]
    ax2.set_facecolor('#f8fafc')
    ax2.scatter(x1_c0, x2_c0, c='#ef4444', s=38, alpha=0.85, edgecolors='none', label='Class 0 ($y=0$)')
    ax2.scatter(x1_c1, x2_c1, c='#10b981', s=38, alpha=0.85, edgecolors='none', label='Class 1 ($y=1$)')

    x_vals = np.linspace(-2.5, 2.5, 100)
    y_vals = -0.8 * x_vals
    ax2.plot(x_vals, y_vals, color='#2563eb', linewidth=3.0,
             label=r'Oblique Hyperplane: $\mathbf{w}^T \mathbf{x} = \theta$')

    w_vec = [0.8 / np.sqrt(0.8**2 + 1.0**2), 1.0 / np.sqrt(0.8**2 + 1.0**2)]
    ax2.quiver(0.0, 0.0, w_vec[0], w_vec[1], angles='xy', scale_units='xy', scale=1.05,
               color='#7c3aed', width=0.018, label=r'Unit Normal $\mathbf{w} \in S^1$ ($\|\mathbf{w}\|_2=1$)')

    ax2.text(0.65, 0.72, r'$\phi \approx 51.3^\circ$' + '\n' + r'$\mathbf{w}=[\cos\phi, \sin\phi]^T$',
             fontsize=10.5, fontweight='bold', color='#5b21b6',
             bbox=dict(boxstyle='round,pad=0.35', fc='#f5f3ff', ec='#8b5cf6', lw=1.3, alpha=0.95))

    ax2.set_title('(b) EvoBoost (Bivariate Oblique Split)\nSingle Linear Cut ($D=1$, 2 Leaves)',
                  fontsize=12.5, fontweight='bold', pad=12, color='#0f172a')
    ax2.set_xlabel('Feature $x_1$', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Feature $x_2$', fontsize=12, fontweight='bold')
    ax2.tick_params(labelsize=11)
    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.grid(True, linestyle=':', alpha=0.55, color='#cbd5e1')
    ax2.legend(loc='lower left', framealpha=0.95, fontsize=10.5)

    plt.tight_layout(w_pad=2.5)
    save_path = os.path.join(out_dir, "fig3_2_oblique_geometry.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[OK] Generated: {save_path}")


def generate_fig3_3_chromosome_dna():
    """Generates Figure: 0-Based SoA Tree Topology and Chromosome Encoding Schema."""
    fig, ax = plt.subplots(figsize=(13.6, 6.9), dpi=300)
    ax.set_facecolor('#ffffff')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Title
    ax.text(0.5, 0.96, "EvoBoost SoA Chromosome Encoding & Decoupled Leaf Optimization",
            fontsize=15, fontweight='bold', ha='center', va='center', color='#0f172a')
    ax.text(0.5, 0.912, r"Genotype $\mathbf{C} = [\mathbf{g}_0, \dots, \mathbf{g}_{K-1}]$ encodes internal splits; terminal leaf weights $w_j^*$ are solved analytically.",
            fontsize=11, ha='center', va='center', color='#475569')

    # --- Draw Tree Topology on Left (0-based BFS indices: 0, 1, 2; leaves 3, 4, 5, 6) ---
    node0 = patches.FancyBboxPatch((0.20, 0.68), 0.23, 0.125, boxstyle="round,pad=0.015",
                                   ec="#2563eb", fc="#eff6ff", lw=2.2)
    ax.add_patch(node0)
    ax.text(0.315, 0.742, "Node 0 (Root)\n" + r"$\mathbf{w}_0^T \mathbf{x} \geq \theta_0$",
            ha='center', va='center', fontsize=11, fontweight='bold', color='#1e3a8a')

    node1 = patches.FancyBboxPatch((0.055, 0.44), 0.21, 0.12, boxstyle="round,pad=0.015",
                                   ec="#2563eb", fc="#eff6ff", lw=2.2)
    ax.add_patch(node1)
    ax.text(0.16, 0.50, "Node 1\n" + r"$\mathbf{w}_1^T \mathbf{x} \geq \theta_1$",
            ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1e3a8a')

    node2 = patches.FancyBboxPatch((0.365, 0.44), 0.21, 0.12, boxstyle="round,pad=0.015",
                                   ec="#2563eb", fc="#eff6ff", lw=2.2)
    ax.add_patch(node2)
    ax.text(0.47, 0.50, "Node 2\n" + r"$\mathbf{w}_2^T \mathbf{x} \geq \theta_2$",
            ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1e3a8a')

    # Edges Root -> Children
    ax.plot([0.255, 0.16], [0.665, 0.575], color="#2563eb", lw=2.2)
    ax.plot([0.375, 0.47], [0.665, 0.575], color="#2563eb", lw=2.2)

    # Leaves (Slots 3, 4, 5, 6 in SoA BFS indexing, clean gap between boxes)
    leaf_coords = [(0.016, 0.205), (0.172, 0.205), (0.332, 0.205), (0.488, 0.205)]
    leaf_ids = [3, 4, 5, 6]
    for leaf_id, (lx, ly) in zip(leaf_ids, leaf_coords):
        leaf_patch = patches.FancyBboxPatch((lx, ly), 0.118, 0.12, boxstyle="round,pad=0.011",
                                            ec="#059669", fc="#ecfdf5", lw=2.0)
        ax.add_patch(leaf_patch)
        ax.text(lx + 0.059, ly + 0.060,
                f"Leaf {leaf_id}\n" + r"$w_{" + str(leaf_id) + r"}^* = -\frac{G_" + str(leaf_id) + r"}{H_" + str(leaf_id) + r"+\lambda}$",
                ha='center', va='center', fontsize=9.6, fontweight='bold', color='#065f46')

    ax.plot([0.12, 0.075], [0.425, 0.336], color="#059669", lw=2.0, ls="--")
    ax.plot([0.20, 0.231], [0.425, 0.336], color="#059669", lw=2.0, ls="--")
    ax.plot([0.43, 0.391], [0.425, 0.336], color="#059669", lw=2.0, ls="--")
    ax.plot([0.51, 0.547], [0.425, 0.336], color="#059669", lw=2.0, ls="--")

    # --- Draw Chromosome Array on Right ---
    ax.text(0.805, 0.825, r"Chromosome Vector $\mathbf{C} = [\mathbf{g}_0, \mathbf{g}_1, \mathbf{g}_2]$",
            ha='center', va='center', fontsize=12, fontweight='bold', color='#0f172a')
    ax.text(0.805, 0.778, "(Fixed-Capacity SoA Array, $K = 2^D - 1$)",
            ha='center', va='center', fontsize=10, color='#64748b')

    genes = [
        ("Gene 0 (Encodes Node 0)", r"$\mathbf{g}_0 = (f_{0,1}, f_{0,2}, \phi_0, \theta_0, b_{0,\mathrm{nan}})$", 0.615),
        ("Gene 1 (Encodes Node 1)", r"$\mathbf{g}_1 = (f_{1,1}, f_{1,2}, \phi_1, \theta_1, b_{1,\mathrm{nan}})$", 0.450),
        ("Gene 2 (Encodes Node 2)", r"$\mathbf{g}_2 = (f_{2,1}, f_{2,2}, \phi_2, \theta_2, b_{2,\mathrm{nan}})$", 0.285),
    ]

    for g_title, g_math, gy in genes:
        gene_box = patches.FancyBboxPatch((0.645, gy), 0.32, 0.12, boxstyle="round,pad=0.014",
                                          ec="#7c3aed", fc="#f5f3ff", lw=2.0)
        ax.add_patch(gene_box)
        ax.text(0.805, gy + 0.082, g_title, ha='center', va='center', fontsize=10.5, fontweight='bold', color='#5b21b6')
        ax.text(0.805, gy + 0.036, g_math, ha='center', va='center', fontsize=10.2, color='#4c1d95')

    # Bottom Decoupling Callout Box
    notice_box = patches.FancyBboxPatch((0.02, 0.025), 0.955, 0.13, boxstyle="round,pad=0.014",
                                        ec="#d97706", fc="#fffbeb", lw=1.8)
    ax.add_patch(notice_box)
    ax.text(0.4975, 0.120, "DECOUPLED DESIGN PRINCIPLE (HYBRID ANALYTIC-GENETIC ARCHITECTURE)",
            ha='center', va='center', fontsize=10.5, fontweight='bold', color='#b45309')
    ax.text(0.4975, 0.062,
            "1. Evolutionary search optimizes only internal split parameters (feature pair $f_1, f_2$, angle $\\phi$, threshold $\\theta$, NaN bit $b_{\\mathrm{nan}}$; $f_{k,1}=-1$ stops early).\n"
            "2. Terminal leaf weights $w_j^*$ are excluded from the chromosome and solved deterministically in closed form.",
            ha='center', va='center', fontsize=9.8, color='#78350f', linespacing=1.4)

    plt.tight_layout(pad=0.2)
    save_path = os.path.join(out_dir, "fig3_3_chromosome_dna.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[OK] Generated: {save_path}")


def generate_fig3_4_taylor_parabola():
    """Generates Figure: 2nd-Order Taylor Approximation and Analytic Leaf Optimization."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=300)

    # ---- Panel (a): True Logistic Loss vs 1st-Order vs 2nd-Order Taylor ----
    ax1 = axes[0]
    ax1.set_facecolor('#f8fafc')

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

    ax1.plot(dw, true_loss, color='#0f172a', lw=3.0, label=r'True Loss $l(y_i, \hat{y}_i^{(m-1)} + f_m)$')
    ax1.plot(dw, first_order, color='#ef4444', lw=2.5, ls='--', label=r'1st-Order Linear ($g_i f_m$)')
    ax1.plot(dw, second_order, color='#2563eb', lw=2.8, ls='-.', label=r'2nd-Order Taylor ($g_i f_m + \frac{1}{2}h_i f_m^2$)')

    ax1.scatter([0.0], [l0], color='#dc2626', s=85, zorder=5, label=r'Current Point ($\hat{y}_i^{(m-1)}, f_m=0$)')
    ax1.axvline(0.0, color='#94a3b8', ls=':', lw=1.4)

    ax1.set_title('(a) Local 2nd-Order Taylor Approximation\nSlope ($g_i$) and Curvature ($h_i$)',
                  fontsize=13, fontweight='bold', pad=12, color='#0f172a')
    ax1.set_xlabel(r'Tree Prediction Step $f_m(\mathbf{x}_i)$', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Pointwise Loss Value', fontsize=12, fontweight='bold')
    ax1.tick_params(labelsize=11)
    ax1.set_xlim(-1.8, 2.3)
    ax1.set_ylim(0.0, 2.25)
    ax1.grid(True, linestyle=':', alpha=0.55, color='#cbd5e1')
    ax1.legend(loc='upper right', framealpha=0.96, fontsize=10.5)

    # ---- Panel (b): Leaf-Level Quadratic Surrogate & Closed-Form Minimum w_j^* ----
    ax2 = axes[1]
    ax2.set_facecolor('#f8fafc')

    G_j = -12.0
    H_j = 8.0
    w = np.linspace(-0.5, 2.5, 250)

    configs = [
        (0.0, '#10b981', '-', r'Unregularized ($\lambda = 0 \Rightarrow w_j^* = 1.50$)'),
        (4.0, '#2563eb', '--', r'Moderate L2 ($\lambda = 4 \Rightarrow w_j^* = 1.00$)'),
        (12.0, '#7c3aed', '-.', r'Strong L2 ($\lambda = 12 \Rightarrow w_j^* = 0.60$)'),
    ]

    for lam, col, ls, lbl in configs:
        surrogate = G_j * w + 0.5 * (H_j + lam) * (w ** 2)
        w_opt = -G_j / (H_j + lam)
        min_val = G_j * w_opt + 0.5 * (H_j + lam) * (w_opt ** 2)
        ax2.plot(w, surrogate, color=col, lw=2.8, ls=ls, label=lbl)
        ax2.scatter([w_opt], [min_val], color=col, s=75, zorder=5)
        ax2.plot([w_opt, w_opt], [-10, min_val], color=col, ls=':', lw=1.5, alpha=0.85)

    ax2.axhline(0.0, color='#94a3b8', ls=':', lw=1.2)
    ax2.text(1.42, -8.35, r'Closed-Form Minimum:' + '\n' + r'$w_j^* = -\frac{G_j}{H_j + \lambda}$',
             fontsize=11.5, fontweight='bold', color='#1e3a8a',
             bbox=dict(boxstyle='round,pad=0.4', fc='#eff6ff', ec='#2563eb', lw=1.4, alpha=0.96))

    ax2.set_title('(b) Closed-Form Analytic Leaf Optimization\nConvex Surrogate & L2 Shrinkage',
                  fontsize=13, fontweight='bold', pad=12, color='#0f172a')
    ax2.set_xlabel(r'Candidate Leaf Weight $w_j$', fontsize=12, fontweight='bold')
    ax2.set_ylabel(r'Leaf Objective $G_j w_j + \frac{1}{2}(H_j + \lambda)w_j^2$', fontsize=12, fontweight='bold')
    ax2.tick_params(labelsize=11)
    ax2.set_xlim(-0.4, 2.4)
    ax2.set_ylim(-10.0, 5.2)
    ax2.grid(True, linestyle=':', alpha=0.55, color='#cbd5e1')
    ax2.legend(loc='upper left', framealpha=0.96, fontsize=10.5)

    plt.tight_layout(w_pad=2.5)
    save_path = os.path.join(out_dir, "fig3_4_taylor_parabola.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[OK] Generated: {save_path}")


if __name__ == "__main__":
    generate_fig3_1_workflow()
    generate_fig3_2_oblique_geometry()
    generate_fig3_3_chromosome_dna()
    generate_fig3_4_taylor_parabola()
    print("\nAll 4 thesis methodology figures successfully generated!")
