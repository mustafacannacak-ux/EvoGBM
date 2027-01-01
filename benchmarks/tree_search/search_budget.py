"""Experiment: how well does each boosted tree have to be searched?

RULES (fixed before the first run)
Data       All downloaded tables with one tree per round: 37 binary and regression tables of the 49 new ones and
           10 of the 15 development tables. At most 2000 rows (seed 0). Regression targets are scaled to unit variance.
Splits     5-fold cross-validation (seed 30), 20% of each training fold for early stopping: patience 30, at most
           1000 trees, so that a weak search can make up for it with more trees. Trees have 15 node slots.
           Learning rate 0.10 or 0.15, everything else as released.
Searches   genetic      the released genetic search, thresholds evolve
           random       the same number of trees from the initial distribution, the best one is kept
           memetic      genetic search with mutation rate 0.20 and a local search: every split takes the best of 64 cuts
           random_cuts  random search with the same local search (the control for memetic)
Budget     56, 219, 816, 3252 and 12984 evaluated trees per fitted tree
           (population x generations 12x5, 30x8, 60x15 = released, 120x30, 240x60).
Measures   quality of the first tree (gain, all searches see the same data), number of trees, test loss with early
           stopping, and test loss of the first 30 trees (fewer if stopping kept fewer).
Questions  on the test loss with early stopping, log ratio per dataset, two-sided Wilcoxon, Holm over five:
             1. genetic 12984 against 816           2. memetic 12984 against 816
             3. genetic against random at 12984     4. memetic against random_cuts at 12984
             5. memetic against genetic at 816
           p < 0.05 counts as a difference. If not, and the 95% bootstrap interval of the mean change lies within
           -1% and +1%, the two count as practically equal; otherwise the question stays open.
           Curves over the budget and the 30-tree results are descriptive. Nothing is changed after seeing results.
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
import corrected_splits as F
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from evogbm import EvoGBMClassifier, EvoGBMRegressor

BUDGETS = {56: (12, 5), 219: (30, 8), 816: (60, 15), 3252: (120, 30), 12984: (240, 60)}
SEARCHES = ("genetic", "random", "memetic", "random_cuts")
DEV = Path.home() / "scikit_learn_data" / "evogbm_dev"
DEVT = {
    1489: ("phoneme", "Class"),
    1504: ("steel_plates", "Class"),
    40983: ("wilt", "class"),
    40701: ("churn", "class"),
    1046: ("mozilla4", "state"),
    189: ("kin8nm", "y"),
    197: ("cpu_act", "usr"),
    287: ("wine_quality", "quality"),
    507: ("space_ga", "ln(VOTES/POP)"),
    225: ("puma8NH", "thetadd3"),
}
TABLES = [("new", i) for i, r in F.META.items() if r["classes"] in (0, 2)] + [
    ("dev", i) for i in DEVT
]


def load(src, i):
    if src == "new":
        name, X, cats, y, reg = F.load(i)
    else:
        name, t = DEVT[i]
        d = pd.read_parquet(DEV / f"{i}.pq")
        y = d.pop(t)
        reg = i in (189, 197, 287, 507, 225)
        if i == 1504:
            d = d.drop(columns=[f"V{k}" for k in range(28, 34)])
        y = y.to_numpy(float) if reg else np.unique(y.astype(str), return_inverse=True)[1]
        X, cats = F.prepare(d)
    if len(y) > 2000:
        keep, _ = train_test_split(
            np.arange(len(y)), train_size=2000, random_state=0, stratify=None if reg else y
        )
        X, y = X.iloc[keep].reset_index(drop=True), y[keep]
    return name, X, cats, (y - y.mean()) / y.std() if reg else y, reg


def probe(base):
    class Probe(base):
        _first = None

        def _evolve_tree(self, *a):
            tree, fit = super()._evolve_tree(*a)
            if self._first is None:
                self._first = fit
            return tree, fit

    return Probe


KIND = {
    (s, r): probe(b)
    for s in (0, 1)
    for r, b in ((False, (EvoGBMClassifier, F.FixedC)[s]), (True, (EvoGBMRegressor, F.FixedR)[s]))
}


def build(search, budget, reg, cats, seed=0):
    pop, gens = BUDGETS[budget] if search in ("genetic", "memetic") else (budget, 1)
    m = KIND[int(search in ("memetic", "random_cuts")), reg](
        n_estimators=1000,
        learning_rate=0.15 if reg else 0.10,
        max_nodes=15,
        random_state=seed,
        cat_features=cats,
        population_size=pop,
        generations=gens,
        mutation_rate=0.20 if search == "memetic" else 0.08,
    )
    m._groups = False
    return m


def loss(reg, raw, y):
    if reg:
        return float(np.sqrt(np.mean((y - raw) ** 2)))
    p = np.clip(1 / (1 + np.exp(-np.asarray(raw, float))), 1e-7, 1 - 1e-7)
    return float(log_loss(y, p, labels=[0, 1]))


def run_job(src, i, fold, search, budget):
    warnings.filterwarnings("ignore")
    name, X, cats, y, reg = load(src, i)
    tr, te = list(
        (KFold if reg else StratifiedKFold)(5, shuffle=True, random_state=30).split(X, y)
    )[fold]
    tr, va = train_test_split(tr, test_size=0.2, random_state=30, stratify=None if reg else y[tr])
    m = build(search, budget, reg, cats, fold)
    t = time.perf_counter()
    m.fit(X.iloc[tr], y[tr], eval_set=(X.iloc[va], y[va]), early_stopping_rounds=30)
    sec = time.perf_counter() - t
    E = m.encoder_.transform(X.iloc[te])
    raw = m._base_margin(len(te))
    early = None
    for k, tree in enumerate(m.trees_, 1):
        m._add_tree(raw, tree, m._predict_one_tree(tree, *E), np.float32(m.learning_rate_))
        if k == min(30, len(m.trees_)):
            early = loss(reg, raw, y[te])
    return dict(
        dataset=name,
        src=src,
        fold=fold,
        search=search,
        budget=budget,
        first=float(m._first),
        loss=loss(reg, raw, y[te]),
        loss30=early,
        trees=int(m.best_iteration_),
        train=float(m.train_loss_history_[m.best_iteration_ - 1]),
        sec=sec,
        reg=reg,
        cats=len(cats),
        n=len(y),
    )


def main(path):
    jobs = [
        (*t, f, s, b)
        for b in sorted(BUDGETS, reverse=True)
        for s in ("memetic", "random_cuts", "genetic", "random")
        for t in TABLES
        for f in range(5)
    ]
    path = Path(path)
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    names = {t: load(*t)[0] for t in TABLES}
    done = {(r["dataset"], r["fold"], r["search"], r["budget"]) for r in rows}
    with ProcessPoolExecutor(14) as pool, open(path, "a") as sink:
        fs = {pool.submit(run_job, *j): j for j in jobs if (names[j[:2]], *j[2:]) not in done}
        for n, f in enumerate(as_completed(fs), 1):
            try:
                sink.write(json.dumps(f.result()) + "\n")
                sink.flush()
            except Exception as e:
                print("FAILED", fs[f], type(e).__name__, str(e)[:200], flush=True)
            if n % 100 == 0:
                print(n, "/", len(fs), time.strftime("%H:%M"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
