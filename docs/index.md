---
title: EvoGBM — Oblique gradient boosting with closed-form leaves
hide:
  - navigation
  - toc
---

<div class="evo-hero" markdown="0">
  <div>
    <div class="evo-meta">evogbm 0.2.0 &middot; MIT &middot; Python 3.10+</div>
    <h1>Oblique gradient boosting with closed-form leaves</h1>
    <p class="evo-lead">
      EvoGBM evolves shallow bivariate hyperplanes on the unit circle S&sup1;
      (<span class="evo-math-inline">cos &phi;<sub>k</sub>&thinsp;x<sub>1</sub> + sin &phi;<sub>k</sub>&thinsp;x<sub>2</sub> &ge; &theta;<sub>k</sub></span>)
      and solves every leaf weight analytically with a second-order Taylor surrogate.
      Built on Numba JIT and compatible with scikit-learn.
    </p>
    <div class="evo-actions">
      <a class="evo-btn-primary" href="installation/">Get started</a>
      <a class="evo-btn-secondary" href="api/estimators/">API reference</a>
    </div>
    <div class="evo-install">
      <span class="evo-install-prompt">$</span>
      <span>pip install evogbm</span>
    </div>
  </div>

  <div class="evo-diagram-panel">
    <div class="evo-diagram-header">
      <span>bivariate split &middot; x<sub>1</sub>, x<sub>2</sub></span>
      <span class="evo-sig-accent">&phi; = 41&deg; &middot; S&sup1;</span>
    </div>
    <svg viewBox="0 0 380 260" role="img" aria-label="Comparison between a single EvoGBM oblique hyperplane and a 6-step axis-aligned staircase">
      <!-- Coordinate grid (4px-aligned geometry) -->
      <g stroke="var(--evo-plot-grid)" stroke-width="1">
        <line x1="40" y1="20" x2="40" y2="220" />
        <line x1="115" y1="20" x2="115" y2="220" />
        <line x1="190" y1="20" x2="190" y2="220" />
        <line x1="265" y1="20" x2="265" y2="220" />
        <line x1="340" y1="20" x2="340" y2="220" />
        <line x1="40" y1="20" x2="340" y2="20" />
        <line x1="40" y1="70" x2="340" y2="70" />
        <line x1="40" y1="120" x2="340" y2="120" />
        <line x1="40" y1="170" x2="340" y2="170" />
        <line x1="40" y1="220" x2="340" y2="220" />
      </g>

      <!-- Axes -->
      <g stroke="var(--evo-plot-axis)" stroke-width="1">
        <line x1="40" y1="220" x2="348" y2="220" />
        <line x1="40" y1="220" x2="40" y2="16" />
      </g>

      <!-- Class A (upper-left, teal) vs Class B (lower-right, muted slate) -->
      <g fill="var(--evo-plot-a)" fill-opacity="0.82">
        <circle cx="72" cy="54" r="3.5" />
        <circle cx="96" cy="40" r="3.5" />
        <circle cx="118" cy="68" r="3.5" />
        <circle cx="84" cy="96" r="3.5" />
        <circle cx="144" cy="48" r="3.5" />
        <circle cx="164" cy="84" r="3.5" />
        <circle cx="108" cy="128" r="3.5" />
        <circle cx="68" cy="148" r="3.5" />
        <circle cx="132" cy="108" r="3.5" />
        <circle cx="188" cy="56" r="3.5" />
        <circle cx="216" cy="42" r="3.5" />
        <circle cx="152" cy="118" r="3.5" />
        <circle cx="92" cy="166" r="3.5" />
        <circle cx="204" cy="78" r="3.5" />
        <circle cx="242" cy="36" r="3.5" />
        <circle cx="122" cy="150" r="3.5" />
        <circle cx="76" cy="190" r="3.5" />
      </g>

      <g fill="var(--evo-plot-b)" fill-opacity="0.58">
        <circle cx="152" cy="200" r="3.5" />
        <circle cx="184" cy="182" r="3.5" />
        <circle cx="212" cy="160" r="3.5" />
        <circle cx="242" cy="136" r="3.5" />
        <circle cx="268" cy="112" r="3.5" />
        <circle cx="298" cy="86" r="3.5" />
        <circle cx="318" cy="60" r="3.5" />
        <circle cx="222" cy="194" r="3.5" />
        <circle cx="256" cy="176" r="3.5" />
        <circle cx="288" cy="154" r="3.5" />
        <circle cx="312" cy="124" r="3.5" />
        <circle cx="192" cy="206" r="3.5" />
        <circle cx="272" cy="200" r="3.5" />
        <circle cx="322" cy="186" r="3.5" />
        <circle cx="304" cy="108" r="3.5" />
        <circle cx="254" cy="152" r="3.5" />
        <circle cx="172" cy="158" r="3.5" />
      </g>

      <!-- Axis-aligned 6-step staircase (dashed, quiet) -->
      <path
        d="M 108 220 L 108 188 L 154 188 L 154 154 L 198 154 L 198 118 L 242 118 L 242 84 L 288 84 L 288 48 L 328 48 L 328 20"
        fill="none"
        stroke="var(--evo-plot-stair)"
        stroke-width="1.5"
        stroke-dasharray="4 4"
      />

      <!-- Single EvoGBM oblique hyperplane -->
      <line x1="94" y1="220" x2="326" y2="20" stroke="var(--evo-plot-a)" stroke-width="2" />

      <!-- Polar angle arc at midpoint -->
      <line x1="190" y1="138" x2="238" y2="138" stroke="var(--evo-plot-axis)" stroke-width="1" stroke-dasharray="2 3" />
      <path d="M 222 138 A 32 32 0 0 0 214 117" fill="none" stroke="var(--evo-plot-a)" stroke-width="1.25" />
      <text x="228" y="131" fill="var(--evo-plot-a)" font-family="IBM Plex Mono, monospace" font-size="11">&phi;</text>

      <!-- Axis labels (non-overlapping) -->
      <text x="356" y="224" text-anchor="start" fill="var(--evo-text-secondary)" font-family="IBM Plex Mono, monospace" font-size="11">x&#8321;</text>
      <text x="40" y="11" text-anchor="middle" fill="var(--evo-text-secondary)" font-family="IBM Plex Mono, monospace" font-size="11">x&#8322;</text>
      <text x="40" y="238" text-anchor="middle" fill="var(--evo-text-muted)" font-family="IBM Plex Mono, monospace" font-size="10">-2</text>
      <text x="190" y="238" text-anchor="middle" fill="var(--evo-text-muted)" font-family="IBM Plex Mono, monospace" font-size="10">0</text>
      <text x="340" y="238" text-anchor="middle" fill="var(--evo-text-muted)" font-family="IBM Plex Mono, monospace" font-size="10">+2</text>
    </svg>
    <div class="evo-diagram-footer">
      <span class="evo-legend-dot"><span class="evo-swatch-line"></span>1 oblique split</span>
      <span class="evo-legend-dot"><span class="evo-swatch-dash"></span>6 axis-aligned cuts</span>
      <span>w* = -G / (H + &lambda;)</span>
    </div>
  </div>
</div>

<div class="evo-strip" markdown="0">
  <div class="evo-metric">
    <div class="evo-metric-value">30</div>
    <div class="evo-metric-label">Tabular benchmarks</div>
    <div class="evo-metric-note">504 features &middot; 5-fold CV</div>
  </div>
  <div class="evo-metric">
    <div class="evo-metric-value">84.17%</div>
    <div class="evo-metric-label">Multi-class accuracy</div>
    <div class="evo-metric-note">mean rank 1.79 (within CD)</div>
  </div>
  <div class="evo-metric">
    <div class="evo-metric-value">0.7637</div>
    <div class="evo-metric-label">Regression mean R&sup2;</div>
    <div class="evo-metric-note">mean rank 1.86 (within CD)</div>
  </div>
  <div class="evo-metric">
    <div class="evo-metric-value">0.37 &micro;s</div>
    <div class="evo-metric-label">CPU inference / sample</div>
    <div class="evo-metric-note">vs 0.74 &micro;s XGBoost (300-row batches)</div>
  </div>
</div>

<div class="evo-split-section" markdown="1">

<div markdown="1">

## Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = EvoGBMClassifier(
    n_estimators=30,
    learning_rate=0.10,
    oblique=True,
    random_state=42,
)
model.fit(X_tr, y_tr)
auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
print(f"ROC-AUC: {auc:.4f}")
```

</div>

<div markdown="1">

## How it works

<div class="evo-spec-list" markdown="0">
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Unit-circle oblique splits</span>
<a class="evo-spec-link" href="theory/">Theory &rarr;</a>
</div>
<p class="evo-spec-desc">Each internal node pairs at most two standardized features by polar angle &phi;<sub>k</sub> on S&sup1;. ObliqueToggleMutation drops the second feature when an axis-aligned cut suffices.</p>
</div>
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Closed-form Taylor leaves</span>
<a class="evo-spec-link" href="benchmarks/">Benchmarks &rarr;</a>
</div>
<p class="evo-spec-desc">Leaf weights are excluded from mutation and solved directly as -G/(H + &lambda;) with a reachable-leaf penalty that prunes unused branches during selection.</p>
</div>
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Ordered encoding &amp; NaN routing</span>
<a class="evo-spec-link" href="user-guide/categoricals-and-nan/">Guide &rarr;</a>
</div>
<p class="evo-spec-desc">EvoTargetEncoder builds leak-free ordered statistics with class-specific one-vs-rest channels for C &ge; 3 and evolves per-node smoothing &alpha;<sub>k</sub> and NaN routing bits.</p>
</div>
<div class="evo-spec-item">
<div class="evo-spec-head">
<span class="evo-spec-title">Oblique gain &amp; ANSI C99 export</span>
<a class="evo-spec-link" href="user-guide/advanced/">Advanced &rarr;</a>
</div>
<p class="evo-spec-desc">Native structural importance aligns with SHAP (&rho; &ge; 0.80 on 27 of 30 datasets). Numerical ensembles compile to standalone C99 via to_c_code().</p>
</div>
</div>

</div>

</div>
