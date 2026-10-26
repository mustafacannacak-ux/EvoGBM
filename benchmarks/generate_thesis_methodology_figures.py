"""
Generate Publication-Quality Figures for Thesis Chapter 3 (Methodology)
========================================================================
1. fig3_1_workflow.png        : Full architecture flowchart (Bilevel Boosting + GA)
2. fig3_2_oblique_geometry.png: Geometric comparison (Axis-aligned staircase vs Oblique cut)
3. fig3_3_chromosome_dna.png  : Tree topology & Chromosome encoding diagram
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
plt.rcParams['axes.edgecolor'] = '#94a3b8'
plt.rcParams['axes.linewidth'] = 1.0


def generate_fig3_1_workflow():
    """Generates Figure 3.1: Complete Architectural Flowchart of EvoBoost."""
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)
    ax.set_facecolor('#ffffff')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Title
    ax.text(0.5, 0.965, "Overall Architectural Workflow of EvoBoost",
            fontsize=14, fontweight='bold', ha='center', va='center', color='#0f172a')
    ax.text(0.5, 0.925, "Sequential Boosting Loop with Inner Evolutionary Tree Search & Closed-Form Leaf Optimization",
            fontsize=10, ha='center', va='center', color='#475569')

    # Outer Boosting Box
    outer_box = patches.FancyBboxPatch((0.03, 0.05), 0.94, 0.83, boxstyle="round,pad=0.015",
                                       ec="#0284c7", fc="#f0f9ff", lw=2, ls="--")
    ax.add_patch(outer_box)
    ax.text(0.06, 0.855, r"Boosting Round $m \in \{1, \dots, M\}$",
            fontsize=10.5, fontweight='bold', va='center', color='#0369a1')

    # Step 1: Input Residuals & Gradients (Top Left)
    s1 = patches.FancyBboxPatch((0.10, 0.68), 0.24, 0.13, boxstyle="round,pad=0.015",
                                ec="#64748b", fc="#ffffff", lw=1.8)
    ax.add_patch(s1)
    ax.text(0.22, 0.775, "1. Loss & Residuals", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#0f172a')
    ax.text(0.22, 0.72, r"$g_i = \partial l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i$" + "\n" +
                        r"$h_i = \partial^2 l(y_i, \hat{y}_i^{(m-1)}) / \partial \hat{y}_i^2$",
            ha='center', va='center', fontsize=8.5, color='#334155')

    # Step 2: GA Population Initialization (Top Right)
    s2 = patches.FancyBboxPatch((0.43, 0.68), 0.28, 0.13, boxstyle="round,pad=0.015",
                                ec="#8b5cf6", fc="#f5f3ff", lw=1.8)
    ax.add_patch(s2)
    ax.text(0.57, 0.775, "2. Population Initialization", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#5b21b6')
    ax.text(0.57, 0.72, r"$\mathcal{P}_0 = \{\mathbf{C}_1, \dots, \mathbf{C}_{N_p}\}$" + "\n" +
                        r"Random Bivariate Oblique Splits",
            ha='center', va='center', fontsize=8.5, color='#4c1d95')

    # Arrow Step 1 -> Step 2
    ax.annotate("", xy=(0.415, 0.745), xytext=(0.355, 0.745),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=2.0, color="#0369a1"))

    # Step 3: Evolutionary Loop Box (Inner Loop on Right)
    ga_box = patches.FancyBboxPatch((0.40, 0.18), 0.54, 0.43, boxstyle="round,pad=0.015",
                                    ec="#7c3aed", fc="#faf5ff", lw=2.0)
    ax.add_patch(ga_box)
    ax.text(0.67, 0.585, r"3. Evolutionary Generations ($t = 1, \dots, G_{\max}$)",
            fontsize=10, fontweight='bold', color='#6d28d9', ha='center', va='center')

    # Arrow Step 2 -> Step 3
    ax.annotate("", xy=(0.57, 0.625), xytext=(0.57, 0.665),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=2.0, color="#7c3aed"))

    # Inside GA: Leaf Aggregates
    g1 = patches.FancyBboxPatch((0.425, 0.40), 0.22, 0.13, boxstyle="round,pad=0.012",
                                ec="#059669", fc="#ecfdf5", lw=1.6)
    ax.add_patch(g1)
    ax.text(0.535, 0.495, "Leaf Aggregates", ha='center', va='center', fontsize=9, fontweight='bold', color='#065f46')
    ax.text(0.535, 0.44, r"$G_j = \sum_{i \in I_j} g_i, \; H_j = \sum_{i \in I_j} h_i$" + "\n" +
                         r"$w_j^* = -\frac{G_j}{H_j + \lambda}$",
            ha='center', va='center', fontsize=8.5, color='#047857')

    # Inside GA: Taylor Fitness
    g2 = patches.FancyBboxPatch((0.695, 0.40), 0.22, 0.13, boxstyle="round,pad=0.012",
                                ec="#059669", fc="#ecfdf5", lw=1.6)
    ax.add_patch(g2)
    ax.text(0.805, 0.495, "Taylor Fitness (Gain)", ha='center', va='center', fontsize=9, fontweight='bold', color='#065f46')
    ax.text(0.805, 0.44, r"$\mathrm{Gain} = \frac{1}{2}\sum_{j=1}^T \frac{G_j^2}{H_j+\lambda} - \gamma T$",
            ha='center', va='center', fontsize=8.5, color='#047857')

    # Arrow g1 -> g2
    ax.annotate("", xy=(0.683, 0.465), xytext=(0.657, 0.465),
                arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", lw=1.8, color="#059669"))

    # Inside GA: Genetic Operators
    g3 = patches.FancyBboxPatch((0.425, 0.21), 0.49, 0.13, boxstyle="round,pad=0.012",
                                ec="#7c3aed", fc="#ffffff", lw=1.6)
    ax.add_patch(g3)
    ax.text(0.67, 0.31, "Genetic Operators & Reproduction", ha='center', va='center', fontsize=9, fontweight='bold', color='#5b21b6')
    ax.text(0.67, 0.25, "• Elitism: Preserve Best Chromosome $\\mathbf{C}^*$\n"
                        "• Tournament Selection ($k_{\\mathrm{tour}}$) & Subspace Resampling ($p_m$)\n"
                        "• Gaussian Perturbation: $\\phi_k' = \\phi_k + \\epsilon_\\phi, \\; \\theta_k' = \\theta_k + \\epsilon_\\theta$",
            ha='center', va='center', fontsize=8, color='#4c1d95')

    # Arrows inside GA loop (g2 -> g3 -> g1)
    ax.annotate("", xy=(0.76, 0.352), xytext=(0.805, 0.388),
                arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", lw=1.5, color="#7c3aed"))
    ax.annotate("", xy=(0.535, 0.388), xytext=(0.58, 0.352),
                arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", lw=1.5, color="#7c3aed"))

    # Step 4: Extract Fittest Tree (Middle Left)
    s4 = patches.FancyBboxPatch((0.10, 0.39), 0.24, 0.15, boxstyle="round,pad=0.015",
                                ec="#0284c7", fc="#ffffff", lw=1.8)
    ax.add_patch(s4)
    ax.text(0.22, 0.505, "4. Optimal Weak Tree", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#0369a1')
    ax.text(0.22, 0.44, "Decode Elite $\\mathbf{C}^*$\n"
                        "Assign Analytical Weights $w_j^*$\n"
                        "Construct Weak Learner $f_m(\\mathbf{x})$",
            ha='center', va='center', fontsize=8.2, color='#0f172a')

    # Arrow Step 3 (GA Box left edge) -> Step 4 (Right edge)
    ax.annotate("", xy=(0.355, 0.465), xytext=(0.385, 0.465),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=2.0, color="#0284c7"))

    # Step 5: Ensemble Update with Shrinkage (Bottom Left)
    s5 = patches.FancyBboxPatch((0.10, 0.13), 0.24, 0.14, boxstyle="round,pad=0.015",
                                ec="#0284c7", fc="#ffffff", lw=1.8)
    ax.add_patch(s5)
    ax.text(0.22, 0.235, "5. Ensemble Update", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#0369a1')
    ax.text(0.22, 0.175, r"$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot f_m(\mathbf{x})$" + "\n" +
                         r"Shrinkage Factor $\eta \in (0, 1]$",
            ha='center', va='center', fontsize=8.2, color='#0f172a')

    # Arrow Step 4 -> Step 5
    ax.annotate("", xy=(0.22, 0.285), xytext=(0.22, 0.375),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=2.0, color="#0284c7"))

    # Loop back arrow from Step 5 left side up to Step 1 left side
    ax.plot([0.085, 0.055, 0.055], [0.20, 0.20, 0.745], color="#dc2626", lw=2.0, ls="-.")
    ax.annotate("", xy=(0.085, 0.745), xytext=(0.055, 0.745),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=2.0, color="#dc2626"))
    ax.text(0.045, 0.47, "Next Iteration ($m \\leftarrow m+1$)",
            rotation=90, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#dc2626')

    plt.tight_layout()
    save_path = os.path.join(out_dir, "fig3_1_workflow.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Generated: {save_path}")


def generate_fig3_2_oblique_geometry():
    """Generates Figure 3.2: Axis-Aligned Staircase vs Bivariate Oblique Hyperplane."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=300)
    np.random.seed(42)

    # Synthetic correlated 2D data
    n = 120
    x1_c0 = np.random.uniform(-2.2, 1.2, n)
    x2_c0 = -0.8 * x1_c0 - 0.7 + np.random.normal(0, 0.35, n)

    x1_c1 = np.random.uniform(-1.2, 2.2, n)
    x2_c1 = -0.8 * x1_c1 + 0.7 + np.random.normal(0, 0.35, n)

    # ------------------ (a) Axis-Aligned Tree (XGBoost) ------------------
    ax1 = axes[0]
    ax1.set_facecolor('#f8fafc')
    ax1.scatter(x1_c0, x2_c0, c='#ef4444', s=30, alpha=0.85, edgecolors='none', label='Class 0 ($y=0$)')
    ax1.scatter(x1_c1, x2_c1, c='#10b981', s=30, alpha=0.85, edgecolors='none', label='Class 1 ($y=1$)')

    # Axis-aligned staircase partitioning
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
        ax1.plot(seg_x, seg_y, color='#dc2626', linestyle='--', linewidth=2.2, label=lbl)

    ax1.set_title('(a) Axis-Aligned Tree (XGBoost / LightGBM)\nStaircase Effect (Deep Tree, $D \\geq 5$, 6 Leaves)',
                  fontsize=11, fontweight='bold', pad=12, color='#0f172a')
    ax1.set_xlabel('Feature $x_1$', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Feature $x_2$', fontsize=10, fontweight='bold')
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-2.5, 2.5)
    ax1.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')
    ax1.legend(loc='lower left', framealpha=0.95, fontsize=9)

    # ------------------ (b) Bivariate Oblique (EvoBoost) ------------------
    ax2 = axes[1]
    ax2.set_facecolor('#f8fafc')
    ax2.scatter(x1_c0, x2_c0, c='#ef4444', s=30, alpha=0.85, edgecolors='none', label='Class 0 ($y=0$)')
    ax2.scatter(x1_c1, x2_c1, c='#10b981', s=30, alpha=0.85, edgecolors='none', label='Class 1 ($y=1$)')

    # Oblique separating hyperplane: 0.8 x1 + 1.0 x2 = 0 => x2 = -0.8 x1
    x_vals = np.linspace(-2.5, 2.5, 100)
    y_vals = -0.8 * x_vals
    ax2.plot(x_vals, y_vals, color='#2563eb', linewidth=2.8,
             label=r'Oblique Hyperplane: $\mathbf{w}^T \mathbf{x} = \theta$')

    # Draw unit normal vector w = [cos phi, sin phi]
    w_vec = [0.8 / np.sqrt(0.8**2 + 1.0**2), 1.0 / np.sqrt(0.8**2 + 1.0**2)]
    ax2.quiver(0.0, 0.0, w_vec[0], w_vec[1], angles='xy', scale_units='xy', scale=1.1,
               color='#7c3aed', width=0.016, label=r'Unit Normal $\mathbf{w} \in S^1$ ($\|\mathbf{w}\|_2=1$)')

    # Cleanly placed annotation of angle phi with background box
    ax2.text(0.68, 0.72, r'$\phi \approx 51.3^\circ$' + '\n' + r'$\mathbf{w}=[\cos\phi, \sin\phi]^T$',
             fontsize=9, fontweight='bold', color='#5b21b6',
             bbox=dict(boxstyle='round,pad=0.3', fc='#f5f3ff', ec='#8b5cf6', alpha=0.92))

    ax2.set_title('(b) EvoBoost (Bivariate Oblique Split)\nSingle Linear Partition (Shallow Tree, $D=1$, 2 Leaves)',
                  fontsize=11, fontweight='bold', pad=12, color='#0f172a')
    ax2.set_xlabel('Feature $x_1$', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Feature $x_2$', fontsize=10, fontweight='bold')
    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')
    ax2.legend(loc='lower left', framealpha=0.95, fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "fig3_2_oblique_geometry.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Generated: {save_path}")


def generate_fig3_3_chromosome_dna():
    """Generates Figure 3.3: Tree Topology and Chromosome Encoding Schema."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    ax.set_facecolor('#ffffff')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Title
    ax.text(0.5, 0.96, "EvoBoost Chromosome Encoding & Bilevel Leaf Optimization",
            fontsize=13.5, fontweight='bold', ha='center', va='center', color='#0f172a')
    ax.text(0.5, 0.915, r"Genotype $\mathbf{C} = [\mathbf{g}_1, \dots, \mathbf{g}_K]$ encodes internal split geometries; Terminal leaf weights $w_j^*$ are solved analytically.",
            fontsize=9.5, ha='center', va='center', color='#475569')

    # --- Draw Tree Topology on Left ---
    # Node 1 (Root): x in [0.22, 0.44], y in [0.68, 0.80]
    node1 = patches.FancyBboxPatch((0.22, 0.68), 0.22, 0.12, boxstyle="round,pad=0.015",
                                   ec="#3b82f6", fc="#eff6ff", lw=2)
    ax.add_patch(node1)
    ax.text(0.33, 0.74, "Node 1 (Root)\n" + r"$\mathbf{w}_1^T \mathbf{x} \geq \theta_1$",
            ha='center', va='center', fontsize=9, fontweight='bold', color='#1e3a8a')

    # Node 2 (Left child): x in [0.07, 0.27], y in [0.44, 0.55]
    node2 = patches.FancyBboxPatch((0.07, 0.44), 0.20, 0.11, boxstyle="round,pad=0.015",
                                   ec="#3b82f6", fc="#eff6ff", lw=2)
    ax.add_patch(node2)
    ax.text(0.17, 0.495, "Node 2\n" + r"$\mathbf{w}_2^T \mathbf{x} \geq \theta_2$",
            ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1e3a8a')

    # Node 3 (Right child): x in [0.39, 0.59], y in [0.44, 0.55]
    node3 = patches.FancyBboxPatch((0.39, 0.44), 0.20, 0.11, boxstyle="round,pad=0.015",
                                   ec="#3b82f6", fc="#eff6ff", lw=2)
    ax.add_patch(node3)
    ax.text(0.49, 0.495, "Node 3\n" + r"$\mathbf{w}_3^T \mathbf{x} \geq \theta_3$",
            ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1e3a8a')

    # Clean connecting lines between box boundaries
    ax.plot([0.27, 0.17], [0.665, 0.565], color="#3b82f6", lw=2.0)
    ax.plot([0.39, 0.49], [0.665, 0.565], color="#3b82f6", lw=2.0)

    # Leaves (Green boxes with analytical formulas)
    leaf_coords = [(0.03, 0.21), (0.185, 0.21), (0.355, 0.21), (0.51, 0.21)]
    for idx, (lx, ly) in enumerate(leaf_coords):
        leaf_patch = patches.FancyBboxPatch((lx, ly), 0.13, 0.11, boxstyle="round,pad=0.012",
                                            ec="#10b981", fc="#ecfdf5", lw=2)
        ax.add_patch(leaf_patch)
        ax.text(lx + 0.065, ly + 0.055,
                f"Leaf {idx+1}\n" + r"$w_{" + str(idx+1) + r"}^* = -\frac{G_" + str(idx+1) + r"}{H_" + str(idx+1) + r"+\lambda}$",
                ha='center', va='center', fontsize=8, fontweight='bold', color='#065f46')

    # Branch lines from Node 2 & Node 3 bottom edge (y=0.425) to Leaf top edge (y=0.332)
    ax.plot([0.13, 0.095], [0.425, 0.332], color="#10b981", lw=1.8, ls="--")
    ax.plot([0.21, 0.25], [0.425, 0.332], color="#10b981", lw=1.8, ls="--")
    ax.plot([0.45, 0.42], [0.425, 0.332], color="#10b981", lw=1.8, ls="--")
    ax.plot([0.53, 0.575], [0.425, 0.332], color="#10b981", lw=1.8, ls="--")

    # --- Draw Chromosome Array on Right ---
    ax.text(0.81, 0.82, r"Chromosome Vector $\mathbf{C} = [\mathbf{g}_1, \mathbf{g}_2, \mathbf{g}_3]$",
            ha='center', va='center', fontsize=10.5, fontweight='bold', color='#0f172a')
    ax.text(0.81, 0.775, "(Fixed-Length Genotype Array, $K = 2^D - 1$)",
            ha='center', va='center', fontsize=8.5, color='#64748b')

    genes = [
        ("Gene 1 (Encodes Node 1)", r"$\mathbf{g}_1 = (f_{1,1}, f_{1,2}, \phi_1, \theta_1)$", 0.62),
        ("Gene 2 (Encodes Node 2)", r"$\mathbf{g}_2 = (f_{2,1}, f_{2,2}, \phi_2, \theta_2)$", 0.46),
        ("Gene 3 (Encodes Node 3)", r"$\mathbf{g}_3 = (f_{3,1}, f_{3,2}, \phi_3, \theta_3)$", 0.30),
    ]

    for g_title, g_math, gy in genes:
        gene_box = patches.FancyBboxPatch((0.67, gy), 0.28, 0.11, boxstyle="round,pad=0.015",
                                          ec="#8b5cf6", fc="#f5f3ff", lw=1.8)
        ax.add_patch(gene_box)
        ax.text(0.81, gy + 0.075, g_title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#5b21b6')
        ax.text(0.81, gy + 0.032, g_math, ha='center', va='center', fontsize=8.5, color='#4c1d95')

    # Bottom Decoupling Callout Box
    notice_box = patches.FancyBboxPatch((0.03, 0.03), 0.92, 0.12, boxstyle="round,pad=0.015",
                                        ec="#f59e0b", fc="#fffbeb", lw=1.6)
    ax.add_patch(notice_box)
    ax.text(0.49, 0.115, "DECOUPLED DESIGN PRINCIPLE (HYBRID ANALYTIC-GENETIC ARCHITECTURE)",
            ha='center', va='center', fontsize=9, fontweight='bold', color='#b45309')
    ax.text(0.49, 0.062,
            "1. Evolutionary Search optimizes ONLY internal node split hyperplanes (feature pair indices $f_1, f_2$, angle $\\phi$, threshold $\\theta$).\n"
            "2. Terminal leaf weights $w_j^*$ are EXCLUDED from the chromosome and solved deterministically in closed form via Eq. (3.9).",
            ha='center', va='center', fontsize=8.2, color='#78350f')

    plt.tight_layout()
    save_path = os.path.join(out_dir, "fig3_3_chromosome_dna.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Generated: {save_path}")


def generate_fig3_4_taylor_parabola():
    """Generates Figure 3.4: 2nd-Order Taylor Approximation and Analytic Leaf Optimization."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300)

    # ---- Panel (a): True Logistic Loss vs 1st-Order vs 2nd-Order Taylor ----
    ax1 = axes[0]
    ax1.set_facecolor('#f8fafc')

    # True binary logistic loss for y=1 around y_hat_0 = -0.5: l(1, y_hat) = log(1 + exp(-y_hat))
    y_hat_0 = -0.5
    dw = np.linspace(-2.0, 2.5, 200)  # step f_m(x_i)
    y_hat = y_hat_0 + dw

    true_loss = np.log(1.0 + np.exp(-y_hat))
    l0 = np.log(1.0 + np.exp(-y_hat_0))
    p0 = 1.0 / (1.0 + np.exp(-y_hat_0))
    g_i = p0 - 1.0          # first derivative
    h_i = p0 * (1.0 - p0)   # second derivative

    first_order = l0 + g_i * dw
    second_order = l0 + g_i * dw + 0.5 * h_i * (dw ** 2)

    ax1.plot(dw, true_loss, color='#0f172a', lw=2.6, label=r'True Nonlinear Loss $l(y_i, \hat{y}_i^{(m-1)} + f_m)$')
    ax1.plot(dw, first_order, color='#ef4444', lw=2.0, ls='--', label=r'1st-Order Linear Approx. ($g_i f_m$)')
    ax1.plot(dw, second_order, color='#2563eb', lw=2.4, ls='-.', label=r'2nd-Order Taylor Parabola ($g_i f_m + \frac{1}{2}h_i f_m^2$)')

    # Mark expansion point
    ax1.scatter([0.0], [l0], color='#dc2626', s=65, zorder=5, label=r'Current Prediction ($\hat{y}_i^{(m-1)}, f_m=0$)')
    ax1.axvline(0.0, color='#94a3b8', ls=':', lw=1.2)

    ax1.set_title('(a) Local 2nd-Order Taylor Approximation\nCapturing Slope ($g_i$) and Local Curvature ($h_i$)',
                  fontsize=11, fontweight='bold', pad=12, color='#0f172a')
    ax1.set_xlabel(r'Tree Prediction Step $f_m(\mathbf{x}_i)$', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Pointwise Loss Value', fontsize=10, fontweight='bold')
    ax1.set_xlim(-1.8, 2.3)
    ax1.set_ylim(0.0, 2.2)
    ax1.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')
    ax1.legend(loc='upper right', framealpha=0.95, fontsize=8.5)

    # ---- Panel (b): Leaf-Level Quadratic Surrogate & Closed-Form Minimum w_j^* ----
    ax2 = axes[1]
    ax2.set_facecolor('#f8fafc')

    G_j = -12.0
    H_j = 8.0
    w = np.linspace(-0.5, 2.5, 200)

    # Unregularized (lambda = 0) vs L2 Regularized (lambda = 4.0, lambda = 12.0)
    configs = [
        (0.0, '#10b981', '-', r'Unregularized ($\lambda = 0 \Rightarrow w_j^* = 1.50$)'),
        (4.0, '#2563eb', '--', r'Moderate L2 ($\lambda = 4 \Rightarrow w_j^* = 1.00$)'),
        (12.0, '#7c3aed', '-.', r'Strong L2 ($\lambda = 12 \Rightarrow w_j^* = 0.60$)'),
    ]

    for lam, col, ls, lbl in configs:
        surrogate = G_j * w + 0.5 * (H_j + lam) * (w ** 2)
        w_opt = -G_j / (H_j + lam)
        min_val = G_j * w_opt + 0.5 * (H_j + lam) * (w_opt ** 2)
        ax2.plot(w, surrogate, color=col, lw=2.3, ls=ls, label=lbl)
        ax2.scatter([w_opt], [min_val], color=col, s=55, zorder=5)
        ax2.plot([w_opt, w_opt], [-10, min_val], color=col, ls=':', lw=1.2, alpha=0.8)

    ax2.axhline(0.0, color='#94a3b8', ls=':', lw=1.0)
    ax2.text(1.45, -8.3, r'Closed-Form Solution:' + '\n' + r'$w_j^* = -\frac{G_j}{H_j + \lambda}$',
             fontsize=9.5, fontweight='bold', color='#1e3a8a',
             bbox=dict(boxstyle='round,pad=0.35', fc='#eff6ff', ec='#3b82f6', alpha=0.95))

    ax2.set_title('(b) Closed-Form Analytic Leaf Weight Optimization\nConvex Surrogate Objective & L2 Shrinkage Effect',
                  fontsize=11, fontweight='bold', pad=12, color='#0f172a')
    ax2.set_xlabel(r'Candidate Leaf Weight $w_j$', fontsize=10, fontweight='bold')
    ax2.set_ylabel(r'Leaf Objective $G_j w_j + \frac{1}{2}(H_j + \lambda)w_j^2$', fontsize=10, fontweight='bold')
    ax2.set_xlim(-0.4, 2.4)
    ax2.set_ylim(-10.0, 5.0)
    ax2.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')
    ax2.legend(loc='upper left', framealpha=0.95, fontsize=8.5)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "fig3_4_taylor_parabola.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Generated: {save_path}")


if __name__ == "__main__":
    generate_fig3_1_workflow()
    generate_fig3_2_oblique_geometry()
    generate_fig3_3_chromosome_dna()
    generate_fig3_4_taylor_parabola()
    print("\nAll 4 thesis methodology figures successfully generated!")
