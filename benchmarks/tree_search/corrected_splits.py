"""Prototype: three corrections to EvoGBM, tested once on 49 new datasets.

RULES (fixed before any of the 49 files was opened)
Data       49 tables of OpenML-CC18 and CTR23, chosen by metadata only (select_tables.py); none was used before.
           At most 3000 rows (seed 0). Columns that OpenML marks as ignored are dropped. Text and boolean
           columns are categorical, missing categories are a category. RMSE on the original target.
Splits     2 seeds (20, 21) x 5-fold cross-validation, 20% of each training fold for early stopping
           (20 rounds, at most 300 trees), learning rate 0.10 (classification) or 0.15 (regression).
Tree size  Small and large tree, chosen by validation loss: 15 or 63 node slots, or depth 4 or 6.
Corrections
  1 gamma   no fixed leaf penalty (gamma = 0), so results do not depend on the unit of the target
  2 cuts    thresholds are computed in each node (best of 64 equal-width cuts, missing values on the better side)
  3 groups  a categorical feature used alone, or paired with another one, splits its categories into two
            groups (sorted by G/(H+10), L2 penalty + 10 for more than two groups, categories with fewer than
            10 rows in the node pooled). Paired with a numeric feature it keeps its target encoding.
Variants   current        EvoGBM as released
           gamma0         correction 1 only
           fixed          all three, genetic search as released
           fixed_nogroup  corrections 1 and 2 (only on tables with categories)
           fast           all three, symmetric trees, level by level, all single features and 4*ceil(sqrt(p)) random pairs
           miter, LightGBM: default settings with the same two depths, for reference only
Outcome    Mean test loss per dataset, log ratio, two-sided Wilcoxon over datasets. Four main questions,
           Holm-corrected, only p < 0.05 counts:
             1. gamma0 against current   2. fixed against current   3. fast against current
             4. fixed against fixed_nogroup, on the tables with categories
           Everything else is exploratory. The methods are not changed after seeing results; only errors that
           stop a table from loading may be repaired, and such repairs are reported.
"""

# ruff: noqa: E402, E741
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _n in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_n, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from evogbm import EvoGBMClassifier, EvoGBMRegressor
from evogbm.core import _evolver

HERE = Path(__file__).parent
DATA = Path.home() / "scikit_learn_data" / "evogbm_new"
CAP = 3000
BINS = 64
SEEDS = (20, 21)
SMOOTH, CAT_L2, MIN_GROUP = 10.0, 10.0, 10
META = {r["id"]: r for r in json.load(open(HERE / "tables.json"))}


@njit(cache=False, error_model="numpy")
def sc(G, H, l):
    return 0.5 * G * G / (H + l)


@njit(cache=False, error_model="numpy")
def best_cut(v, leaf, n_leaf, g, h, lam, HG, HH):
    """Best shared cut of all current leaves: (children score, threshold, missing go right)."""
    lo = np.inf
    hi = -np.inf
    miss = False
    for r in range(len(v)):
        if np.isnan(v[r]):
            miss = True
            continue
        if v[r] < lo:
            lo = v[r]
        if v[r] > hi:
            hi = v[r]
    if not hi > lo:
        return -1.0, np.float32(np.inf), False
    scale = BINS / (hi - lo)
    B = BINS + 1  # the last bin holds missing values
    for z in range(n_leaf * B):
        HG[z] = 0.0
        HH[z] = 0.0
    low = np.full(BINS, np.inf)
    high = np.full(BINS, -np.inf)
    for r in range(len(v)):
        if np.isnan(v[r]):
            b = BINS
        else:
            b = min(int((v[r] - lo) * scale), BINS - 1)
            if v[r] < low[b]:
                low[b] = v[r]
            if v[r] > high[b]:
                high[b] = v[r]
        HG[leaf[r] * B + b] += g[r]
        HH[leaf[r] * B + b] += h[r]
    score = np.zeros((2, BINS - 1))
    for j in range(n_leaf):
        Gm = HG[j * B + BINS]
        Hm = HH[j * B + BINS]
        Gt = 0.0
        Ht = 0.0
        for b in range(BINS):
            Gt += HG[j * B + b]
            Ht += HH[j * B + b]
        if Ht + Hm <= 0.0:
            continue
        GL = 0.0
        HL = 0.0
        for b in range(BINS - 1):
            GL += HG[j * B + b]
            HL += HH[j * B + b]
            GR = Gt - GL
            HR = max(Ht - HL, 0.0)
            score[0, b] += sc(GL + Gm, HL + Hm, lam) + sc(GR, HR, lam)
            if miss:
                score[1, b] += sc(GL, HL, lam) + sc(GR + Gm, HR + Hm, lam)
    side = int(miss and score[1].max() > score[0].max())
    b = int(np.argmax(score[side]))
    left = -np.inf
    right = np.inf
    for z in range(b + 1):
        left = max(left, high[z])
    for z in range(b + 1, BINS):
        right = min(right, low[z])
    th = np.float32(0.5 * (left + right))
    if not np.float64(th) > left:
        th = np.nextafter(np.float32(left), np.float32(np.inf))
    return score[side, b], th, side == 1


@njit(cache=False, error_model="numpy")
def best_group(code, n_cat, leaf, n_leaf, g, h, lam, side):
    """Best split of the categories into two groups; writes 0/1 per category to `side`.
    The gain is regularised, the result is on the same scale as `best_cut`."""
    side[:] = 0
    G = np.zeros(n_cat)
    H = np.zeros(n_cat)
    N = np.zeros(n_cat, np.int64)
    for r in range(len(code)):
        G[code[r]] += g[r]
        H[code[r]] += h[r]
        N[code[r]] += 1
    slot = np.full(n_cat, -1)
    m = 0
    pooled = -1
    for c in range(n_cat):
        if N[c] >= MIN_GROUP:
            slot[c] = m
            m += 1
    for c in range(n_cat):
        if 0 < N[c] < MIN_GROUP:
            if pooled < 0:
                pooled = m
                m += 1
            slot[c] = pooled
    if m < 2:
        return -1.0
    g1 = np.zeros(m)
    h1 = np.zeros(m)
    n1 = np.zeros(m, np.int64)
    for c in range(n_cat):
        if slot[c] >= 0:
            g1[slot[c]] += G[c]
            h1[slot[c]] += H[c]
            n1[slot[c]] += N[c]
    order = np.argsort(g1 / (h1 + SMOOTH), kind="mergesort")
    pos = np.empty(m, np.int64)
    for z in range(m):
        pos[order[z]] = z
    HG = np.zeros((n_leaf, m))
    HH = np.zeros((n_leaf, m))
    for r in range(len(code)):
        z = pos[slot[code[r]]]
        HG[leaf[r], z] += g[r]
        HH[leaf[r], z] += h[r]
    l = lam + (CAT_L2 if m > 2 else 0.0)
    score = np.zeros(m - 1)
    for j in range(n_leaf):
        Gt = HG[j].sum()
        Ht = HH[j].sum()
        if Ht <= 0.0:
            continue
        base = sc(Gt, Ht, lam) - sc(Gt, Ht, l)
        GL = 0.0
        HL = 0.0
        for z in range(m - 1):
            GL += HG[j, z]
            HL += HH[j, z]
            score[z] += base + sc(GL, HL, l) + sc(Gt - GL, max(Ht - HL, 0.0), l)
    b = int(np.argmax(score))
    nl = 0
    for z in range(b + 1):
        nl += n1[order[z]]
    absent = 1 if 2 * nl < len(code) else 0  # categories not seen here follow the larger side
    for c in range(n_cat):
        side[c] = absent if slot[c] < 0 else (1 if pos[slot[c]] > b else 0)
    side[n_cat] = absent  # unseen categories (code -1)
    return score[b]


@njit(cache=False, error_model="numpy")
def value(X, slot, S, C, prior, f, al, r):
    s = slot[f]
    return np.float64(X[f, r]) if s < 0 else (np.float64(S[s, r]) + al * prior) / (C[s, r] + al)


@njit(cache=False)
def is_group(slot, f1, f2, groups):
    return groups and slot[f1] >= 0 and (f2 < 0 or slot[f2] >= 0)


@njit(cache=False, error_model="numpy")
def evaluate_free(
    X,
    slot,
    ncat,
    S,
    C,
    prior,
    F1,
    F2,
    W1,
    W2,
    TH,
    LC,
    RC,
    NAN,
    SM,
    LW,
    g,
    h,
    lam,
    gam,
    groups,
    first,
    fit,
    SIDE,
):
    """Top-down evaluation with computed splits. SIDE (nodes x categories) is filled for the last tree."""
    P, K = F1.shape
    n = X.shape[1]
    val = np.empty(n)
    code = np.empty(n, np.int64)
    zero = np.zeros(n, np.int32)
    HG = np.empty(BINS + 1)
    HH = np.empty(BINS + 1)
    gg = np.empty(n)
    hh = np.empty(n)
    rows = np.empty(n, np.int32)
    buf = np.empty(n, np.int32)
    right = np.empty(n, np.bool_)
    lo = np.zeros(K, np.int64)
    hi = np.zeros(K, np.int64)
    stack = np.empty(K, np.int64)
    side = np.zeros(SIDE.shape[1], np.int8)
    for t in range(first, P):
        for r in range(n):
            rows[r] = r
        for j in range(K):
            LW[t, j] = np.float32(0)
        SIDE[:] = 0
        lo[0] = 0
        hi[0] = n
        stack[0] = 0
        top = 1
        gain = 0.0
        leaves = 0
        while top > 0:
            top -= 1
            k = stack[top]
            a, b = lo[k], hi[k]
            m = b - a
            if F1[t, k] == -1:
                leaves += 1
                if m > 0:
                    G = 0.0
                    H = 0.0
                    for q in range(a, b):
                        G += g[rows[q]]
                        H += h[rows[q]]
                    LW[t, k] = np.float32(-G / (H + lam))
                    gain += sc(G, H, lam)
                continue
            f1, f2 = F1[t, k], F2[t, k]
            w1, w2, al = np.float64(W1[t, k]), np.float64(W2[t, k]), np.float64(SM[t, k])
            for q in range(m):
                gg[q] = g[rows[a + q]]
                hh[q] = h[rows[a + q]]
            if is_group(slot, f1, f2, groups):
                nc = ncat[slot[f1]]
                side[:] = 0
                s = -1.0
                for q in range(m):
                    code[q] = np.int64(X[f1, rows[a + q]])
                if m >= 2:
                    s = best_group(code[:m], nc, zero[:m], 1, gg[:m], hh[:m], lam, side)
                SIDE[k] = side
                for q in range(m):
                    right[q] = side[code[q]] == 1
                if s >= 0.0:  # charge the regularised instead of the plain gain
                    GL = 0.0
                    HL = 0.0
                    GR = 0.0
                    HR = 0.0
                    for q in range(m):
                        if right[q]:
                            GR += gg[q]
                            HR += hh[q]
                        else:
                            GL += gg[q]
                            HL += hh[q]
                    gain -= sc(GL, HL, lam) + sc(GR, HR, lam) - s
            else:
                for q in range(m):
                    r = rows[a + q]
                    x = value(X, slot, S, C, prior, f1, al, r)
                    val[q] = w1 * x + w2 * value(X, slot, S, C, prior, f2, al, r) if f2 >= 0 else x
                TH[t, k] = np.float32(np.inf)
                NAN[t, k] = 0
                if m >= 2:
                    s, th, nr = best_cut(val[:m], zero[:m], 1, gg[:m], hh[:m], lam, HG, HH)
                    if s >= 0.0:
                        TH[t, k] = th
                        NAN[t, k] = 1 if nr else 0
                c = np.float64(TH[t, k])
                for q in range(m):
                    right[q] = NAN[t, k] == 1 if np.isnan(val[q]) else val[q] >= c
            i = a
            e = 0
            for q in range(m):
                r = rows[a + q]
                if right[q]:
                    buf[e] = r
                    e += 1
                else:
                    rows[i] = r
                    i += 1
            for q in range(e):
                rows[i + q] = buf[q]
            L, R = LC[t, k], RC[t, k]
            lo[L], hi[L], lo[R], hi[R] = a, i, i, b
            stack[top] = R
            stack[top + 1] = L
            top += 2
        fit[t] = gain - gam * leaves


@njit(cache=False, error_model="numpy")
def predict_free(X, slot, ncat, S, C, prior, F1, F2, W1, W2, TH, LC, RC, NAN, SM, LW, SIDE, groups):
    n = X.shape[1]
    out = np.empty(n, np.float32)
    for r in range(n):
        k = 0
        while F1[k] != -1:
            f1, f2 = F1[k], F2[k]
            if is_group(slot, f1, f2, groups):
                c = np.int64(X[f1, r])
                right = SIDE[k, c if c >= 0 else ncat[slot[f1]]] == 1
            else:
                al = np.float64(SM[k])
                x = value(X, slot, S, C, prior, f1, al, r)
                if f2 >= 0:
                    x = np.float64(W1[k]) * x + np.float64(W2[k]) * value(
                        X, slot, S, C, prior, f2, al, r
                    )
                right = NAN[k] == 1 if np.isnan(x) else x >= np.float64(TH[k])
            k = RC[k] if right else LC[k]
        out[r] = LW[k]
    return out


@njit(cache=False, error_model="numpy")
def route_level(X, slot, ncat, S, C, prior, f1, f2, w1, w2, al, th, nr, side, leaf):
    grp = is_group(slot, f1, f2, True)
    for r in range(len(leaf)):
        if grp:
            c = np.int64(X[f1, r])
            right = side[c if c >= 0 else ncat[slot[f1]]] == 1
        else:
            x = value(X, slot, S, C, prior, f1, np.float64(al), r)
            if f2 >= 0:
                x = np.float64(w1) * x + np.float64(w2) * value(
                    X, slot, S, C, prior, f2, np.float64(al), r
                )
            right = nr if np.isnan(x) else x >= np.float64(th)
        leaf[r] = 2 * leaf[r] + right


@njit(cache=False, error_model="numpy")
def grow_fast(X, slot, ncat, S, C, prior, g, h, lam, D, maxcat):
    """Symmetric tree, one level at a time; stops early when nothing can be split."""
    p, n = X.shape
    v = np.empty(n)
    leaf = np.zeros(n, np.int32)
    HG = np.empty((1 << D) * (BINS + 1))
    HH = HG.copy()
    code = np.empty(n, np.int64)
    F = np.full((D, 2), -1, np.int32)
    W = np.zeros((D, 2), np.float32)
    A = np.ones(D, np.float32)
    TH = np.zeros(D, np.float32)
    NR = np.zeros(D, np.bool_)
    SIDE = np.zeros((D, maxcat + 1), np.int8)
    side = np.zeros(maxcat + 1, np.int8)
    num = np.array([f for f in range(p) if slot[f] < 0])
    pairs = 4 * int(np.ceil(np.sqrt(p))) if p >= 2 and len(num) else 0
    depth = 0
    for d in range(D):
        top = -1.0
        for c in range(p + pairs):
            f1 = c
            f2 = -1
            w1 = np.float32(1)
            w2 = np.float32(0)
            al = np.float32(1)
            if c >= p:
                f1 = num[np.random.randint(0, len(num))]
                f2 = np.random.randint(0, p)
                while f2 == f1:
                    f2 = np.random.randint(0, p)
                phi = np.random.uniform(-np.pi, np.pi)
                w1 = np.float32(np.cos(phi))
                w2 = np.float32(np.sin(phi))
                al = np.float32(np.random.uniform(0.5, 8.0))
            th = np.float32(0)
            nr = False
            if is_group(slot, f1, f2, True):
                for r in range(n):
                    code[r] = np.int64(X[f1, r])
                s = best_group(code, ncat[slot[f1]], leaf, 1 << d, g, h, lam, side)
            else:
                for r in range(n):
                    x = value(X, slot, S, C, prior, f1, np.float64(al), r)
                    v[r] = (
                        np.float64(w1) * x
                        + np.float64(w2) * value(X, slot, S, C, prior, f2, np.float64(al), r)
                        if f2 >= 0
                        else x
                    )
                s, th, nr = best_cut(v, leaf, 1 << d, g, h, lam, HG, HH)
            if s > top:
                top = s
                F[d, 0] = f1
                F[d, 1] = f2
                W[d, 0] = w1
                W[d, 1] = w2
                A[d] = al
                TH[d] = th
                NR[d] = nr
                SIDE[d] = side
        if top < 0.0:
            break
        route_level(
            X,
            slot,
            ncat,
            S,
            C,
            prior,
            F[d, 0],
            F[d, 1],
            W[d, 0],
            W[d, 1],
            A[d],
            TH[d],
            NR[d],
            SIDE[d],
            leaf,
        )
        depth = d + 1
    G = np.zeros(1 << D)
    H = np.zeros(1 << D)
    gain = 0.0
    for r in range(n):
        G[leaf[r]] += g[r]
        H[leaf[r]] += h[r]
    LW = np.zeros(1 << D, np.float32)
    for j in range(1 << D):
        if H[j] > 0.0:
            LW[j] = np.float32(-G[j] / (H[j] + lam))
            gain += sc(G[j], H[j], lam)
    return F, W, A, TH, NR, SIDE, LW, depth, gain


# ---------------------------------------------------------------- inside the library's boosting loop
CTX = None
_orig = _evolver.PopulationEvolver.evaluate


def evaluate(self, data, prior, gamma, lam):
    if CTX is None:
        return _orig(self, data, prior, gamma, lam)
    k0 = len(self._elite_fitness)
    fit = np.empty(self.population_size)
    fit[:k0] = self._elite_fitness
    f1, th, l, r, lw, nd, sm, f2, w1, w2 = self._gene_arrays(self.matrices)
    evaluate_free(
        data.X_cols,
        data.cat_slot,
        CTX[0],
        data.target_sums,
        data.counts,
        float(prior),
        f1,
        f2,
        w1,
        w2,
        th,
        l,
        r,
        nd,
        sm,
        lw,
        data.gradients,
        data.hessians,
        float(np.float32(lam)),
        float(np.float32(gamma)),
        CTX[1],
        k0,
        fit,
        CTX[2],
    )
    return fit


_evolver.PopulationEvolver.evaluate = evaluate
_KEYS = (
    "feature_matrix",
    "feature_matrix_2",
    "weight_matrix_1",
    "weight_matrix_2",
    "threshold_matrix",
    "left_child_matrix",
    "right_child_matrix",
    "nan_direction_matrix",
    "smoothing_matrix",
    "leaf_weight_matrix",
)


class Fixed:
    _groups = True
    _depth = 0  # _depth > 0: fast symmetric trees

    def _tables(self):
        cats = self.encoder_.categorical_indices_
        slot = np.full(len(self.is_cat_mask_), -1, np.int32)
        slot[cats] = np.arange(len(cats))
        ncat = np.array([len(self.encoder_.category_mappings_[c]) for c in cats] or [0], np.int64)
        return slot, ncat, int(ncat.max())

    def _evolve_tree(self, data, has_categoricals, rng):
        global CTX
        assert len(data.sample_weights) == 0
        slot, ncat, big = self._tables()
        pr = float(self.prior_)
        lam = float(np.float32(self.lambda_reg))
        if self._depth:
            r = grow_fast(
                data.X_cols,
                slot,
                ncat,
                data.target_sums,
                data.counts,
                pr,
                data.gradients,
                data.hessians,
                lam,
                self._depth,
                big,
            )
            return dict(zip(("F", "W", "A", "TH", "NR", "SIDE", "LW", "depth"), r[:8])), float(r[8])
        CTX = (ncat, self._groups, np.zeros((self.max_nodes, big + 1), np.int8))
        try:
            tree, best = super()._evolve_tree(data, has_categoricals, rng)
        finally:
            CTX = None
        m = {k: tree[k][None].copy() for k in _KEYS}
        fit = np.empty(1)
        side = np.zeros((self.max_nodes, big + 1), np.int8)
        evaluate_free(
            data.X_cols,
            slot,
            ncat,
            data.target_sums,
            data.counts,
            pr,
            *[m[k] for k in _KEYS[:9]],
            m[_KEYS[9]],
            data.gradients,
            data.hessians,
            lam,
            float(np.float32(self.gamma)),
            self._groups,
            0,
            fit,
            side,
        )
        assert abs(fit[0] - best) <= 1e-9 * max(1.0, abs(best)), (fit[0], best)
        tree = {k: a[0] for k, a in m.items()}
        tree["SIDE"] = side
        return tree, best

    def _predict_one_tree(self, tree, X_enc, sums, counts):
        slot, ncat, _ = self._tables()
        cats = self.encoder_.categorical_indices_
        X = X_enc.T
        if sums.ndim == 3:
            sums = sums[tree["class_idx"]]
        S, C = (
            (sums[:, cats].T, counts[:, cats].T)
            if cats
            else (np.zeros((1, 1), np.float32).T, np.zeros((1, 1)).T)
        )
        if self._depth:
            leaf = np.zeros(X.shape[1], np.int32)
            for d in range(tree["depth"]):
                route_level(
                    X,
                    slot,
                    ncat,
                    S,
                    C,
                    float(self.prior_),
                    *tree["F"][d],
                    *tree["W"][d],
                    tree["A"][d],
                    tree["TH"][d],
                    tree["NR"][d],
                    tree["SIDE"][d],
                    leaf,
                )
            return tree["LW"][leaf]
        return predict_free(
            X,
            slot,
            ncat,
            S,
            C,
            float(self.prior_),
            *[tree[k] for k in _KEYS[:4]],
            tree["threshold_matrix"],
            tree["left_child_matrix"],
            tree["right_child_matrix"],
            tree["nan_direction_matrix"],
            tree["smoothing_matrix"],
            tree["leaf_weight_matrix"],
            tree["SIDE"],
            self._groups,
        )

    def _pack_ensemble_arrays(self):
        pass

    def predict_raw(self, X):
        E = self.encoder_.transform(self._validate_X_input(X, reset=False))
        out = self._base_margin(len(E[0]))
        for t in self.trees_:
            self._add_tree(out, t, self._predict_one_tree(t, *E), np.float32(self.learning_rate_))
        return out


class FixedC(Fixed, EvoGBMClassifier):
    pass


class FixedR(Fixed, EvoGBMRegressor):
    pass


VARIANTS = ["current", "gamma0", "fixed", "fixed_nogroup", "fast", "miter", "LightGBM"]


def build(v, reg, large, seed, lr, cats):
    common = dict(n_estimators=300, learning_rate=lr, random_state=seed)
    if v == "miter":
        from miter import MiterClassifier, MiterRegressor

        return (MiterRegressor if reg else MiterClassifier)(
            **common, max_depth=6 if large else 4, early_stopping_rounds=20, n_jobs=1
        )
    if v == "LightGBM":
        from lightgbm import LGBMClassifier, LGBMRegressor

        return (LGBMRegressor if reg else LGBMClassifier)(
            **common, max_depth=6 if large else 4, n_jobs=1, verbose=-1
        )
    common.update(
        max_nodes=63 if large else 15, cat_features=cats, gamma=0.05 if v == "current" else 0.0
    )
    if v in ("current", "gamma0"):
        return (EvoGBMRegressor if reg else EvoGBMClassifier)(**common)
    m = (FixedR if reg else FixedC)(**common)
    m._groups = v != "fixed_nogroup"
    m._depth = (6 if large else 4) if v == "fast" else 0
    return m


def fit(v, m, A, ya, B, yb):
    if v == "LightGBM":
        import lightgbm as lgb

        return m.fit(A, ya, eval_set=[(B, yb)], callbacks=[lgb.early_stopping(20, verbose=False)])
    if v == "miter":
        return m.fit(A, ya, eval_set=[(B, yb)])
    return m.fit(A, ya, eval_set=(B, yb), early_stopping_rounds=20)


def loss(reg, m, X, y, K):
    if reg:
        return float(np.sqrt(mean_squared_error(y, m.predict(X))))
    p = np.clip(np.asarray(m.predict_proba(X), float), 1e-7, 1)
    return float(log_loss(y, p / p.sum(1, keepdims=True), labels=np.arange(K)))


def prepare(d):
    """Numbers as float64, everything else as text with 'missing'."""
    d = d.copy()
    cats = []
    for j, c in enumerate(d.columns):
        if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
            d[c] = d[c].astype("float64")
        else:
            d[c] = d[c].astype(object).where(d[c].notna(), "missing").astype(str).astype(object)
            cats.append(j)
    d.columns = [f"c{j}" for j in range(d.shape[1])]
    return d, cats


def load(i):
    r = META[i]
    d = pd.read_parquet(DATA / f"{i}.pq")
    reg = r["classes"] == 0
    ig = r["ignore"] or []
    ig = [ig] if isinstance(ig, str) else ig
    d = d[d[r["target"]].notna()].reset_index(drop=True)
    y = d.pop(r["target"])
    d = d.drop(columns=[c for c in ig if c in d])
    y = y.to_numpy(float) if reg else np.unique(y.astype(str), return_inverse=True)[1]
    if len(y) > CAP:
        keep, _ = train_test_split(
            np.arange(len(y)), train_size=CAP, random_state=0, stratify=None if reg else y
        )
        d, y = d.iloc[keep].reset_index(drop=True), y[keep]
    return (r["name"], *prepare(d), y, reg)


def native(d, cats):
    d = d.copy()
    for j in cats:
        d.isetitem(j, d.iloc[:, j].astype("category"))
    return d


def run_job(i, seed, fold, v):
    warnings.filterwarnings("ignore")
    name, X, cats, y, reg = load(i)
    lr = 0.15 if reg else 0.10
    K = 0 if reg else int(y.max()) + 1
    if v == "fixed_nogroup" and not cats:
        return None
    if v in ("miter", "LightGBM"):
        X = native(X, cats)
    tr, te = list(
        (KFold if reg else StratifiedKFold)(5, shuffle=True, random_state=seed).split(X, y)
    )[fold]
    tr, va = train_test_split(tr, test_size=0.2, random_state=seed, stratify=None if reg else y[tr])
    out = []
    for large in (False, True):
        m = build(v, reg, large, seed, lr, cats)
        t = time.perf_counter()
        fit(v, m, X.iloc[tr], y[tr], X.iloc[va], y[va])
        sec = time.perf_counter() - t
        out.append(
            (
                loss(reg, m, X.iloc[va], y[va], K),
                loss(reg, m, X.iloc[te], y[te], K),
                int(m.best_iteration_),
                sec,
            )
        )
    b = int(out[1][0] < out[0][0])
    return dict(
        id=i,
        dataset=name,
        seed=seed,
        fold=fold,
        variant=v,
        large=b,
        loss=out[b][1],
        rounds=out[b][2],
        sec=out[0][3] + out[1][3],
        cats=len(cats),
        reg=reg,
    )


def main(path):
    w = {
        i: max(1, META[i]["classes"]) * META[i]["p"] ** 0.3 * min(1, META[i]["n"] / CAP)
        for i in META
    }
    jobs = sorted(
        ((i, s, f, v) for v in VARIANTS for i in META for s in SEEDS for f in range(5)),
        key=lambda j: (not j[3].startswith("fixed"), -w[j[0]]),
    )
    path = Path(path)
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    done = {(r["id"], r["seed"], r["fold"], r["variant"]) for r in rows}
    with ProcessPoolExecutor(14) as pool, open(path, "a") as sink:
        fs = {pool.submit(run_job, *j): j for j in jobs if j not in done}
        for n, f in enumerate(as_completed(fs), 1):
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", fs[f], type(e).__name__, str(e)[:200], flush=True)
                continue
            if r:
                sink.write(json.dumps(r) + "\n")
                sink.flush()
            if n % 100 == 0:
                print(n, "/", len(fs), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
