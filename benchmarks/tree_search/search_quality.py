"""How well does EvoGBM's genetic search search? Same boosting states, different searches. Library as released, 15 development datasets."""

# ruff: noqa: E402, E741
import json
import os
import sys
import time
import warnings

for _n in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_n, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
DEV = Path.home() / "scikit_learn_data" / "evogbm_dev"
CAP = 3000
from evogbm import EvoGBMClassifier, EvoGBMRegressor
from evogbm.core import _evolver
from evogbm.core._genetics import seed_numba_rng

T = {
    1489: ("phoneme", "Class"),
    1504: ("steel_plates", "Class"),
    40983: ("wilt", "class"),
    40701: ("churn", "class"),
    1046: ("mozilla4", "state"),
    40984: ("segment", "class"),
    182: ("satimage", "class"),
    60: ("waveform", "class"),
    30: ("page_blocks", "class"),
    181: ("yeast", "class_protein_localization"),
    189: ("kin8nm", "y"),
    197: ("cpu_act", "usr"),
    287: ("wine_quality", "quality"),
    507: ("space_ga", "ln(VOTES/POP)"),
    225: ("puma8NH", "thetadd3"),
}
REG = {189, 197, 287, 507, 225}


def load(i):
    name, t = T[i]
    d = pd.read_parquet(DEV / f"{i}.pq")
    y = d.pop(t)
    if i == 1504:
        d = d.drop(columns=[f"V{k}" for k in range(28, 34)])  # fault indicators give the label away
    y = y.to_numpy(float) if i in REG else np.unique(y.astype(str), return_inverse=True)[1]
    if len(y) > CAP:
        keep, _ = train_test_split(
            np.arange(len(y)), train_size=CAP, random_state=0, stratify=None if i in REG else y
        )
        d, y = d.iloc[keep].reset_index(drop=True), y[keep]
    for c in d:
        d[c] = (
            d[c].astype(float)
            if pd.api.types.is_numeric_dtype(d[c])
            else pd.factorize(d[c].astype(str), sort=True)[0].astype(float)
        )
    return name, d.to_numpy(float), y


ROUNDS = (0, 20, 60)
LOG = None
orig = _evolver.PopulationEvolver.evolve_generation


def active(M, i):
    """The part of a tree that affects predictions (no missing values, no categories in these tables)."""
    out = []
    st = [0]
    while st:
        k = st.pop()
        if M["feature_matrix"][i, k] == -1:
            out.append((k, -1))
            continue
        f2 = int(M["feature_matrix_2"][i, k])
        out.append(
            (
                k,
                int(M["feature_matrix"][i, k]),
                f2,
                float(M["threshold_matrix"][i, k]),
                *(
                    (float(M["weight_matrix_1"][i, k]), float(M["weight_matrix_2"][i, k]))
                    if f2 >= 0
                    else ()
                ),
            )
        )
        st += [int(M["left_child_matrix"][i, k]), int(M["right_child_matrix"][i, k])]
    return tuple(sorted(out))


def evolve(self, fit):
    if LOG is None:
        return orig(self, fit)
    old = {active(self.matrices, i) for i in range(self.population_size)}
    orig(self, fit)
    new = [active(self.matrices, i) for i in range(self.n_elite, self.population_size)]
    LOG.append((sum(t in old for t in new) / len(new), len(set(new)) / len(new)))


_evolver.PopulationEvolver.evolve_generation = evolve
S = {
    "released": {},
    "random": dict(population_size=816, generations=1),
    "mutation 0.20": dict(mutation_rate=0.20),
    "mutation 0.35": dict(mutation_rate=0.35),
    "steps x3": dict(threshold_mutation_scale=0.3, angle_mutation_scale=0.45),
    "mutation 0.20, steps x3": dict(
        mutation_rate=0.2, threshold_mutation_scale=0.3, angle_mutation_scale=0.45
    ),
    "pop 30 x 29 gen": dict(population_size=30, generations=30),
    "pop 120 x 7 gen": dict(population_size=120, generations=7),
    "10x budget": dict(population_size=190, generations=48),
    "10x, mutation 0.20": dict(population_size=190, generations=48, mutation_rate=0.2),
    "random 10x": dict(population_size=8200, generations=1),
    "reference": dict(population_size=1000, generations=150, mutation_rate=0.2),
}


def job(i):
    global LOG
    warnings.filterwarnings("ignore")
    name, X, y = load(i)
    reg = i in REG
    out = []
    C = EvoGBMRegressor if reg else EvoGBMClassifier

    class Probe(C):
        def _evolve_tree(self, data, hc, rng):
            self._n = getattr(self, "_n", -1) + 1
            K = self.n_classes_ if self.is_multiclass_ else 1
            if self._n % K == 0 and self._n // K in ROUNDS:
                keep = {k: getattr(self, k) for s in S.values() for k in s}
                r = self._n // K
                for s, kw in S.items():
                    global LOG
                    for k, v in {**keep, **kw}.items():
                        setattr(self, k, v)
                    for rep in range(1 if s == "reference" else 5):
                        seed_numba_rng(1000 * r + rep)
                        LOG = [] if s in ("released", "mutation 0.20", "mutation 0.35") else None
                        t = time.perf_counter()
                        _, f = super()._evolve_tree(data, hc, np.random.default_rng(rep))
                        t = time.perf_counter() - t
                        out.append(
                            dict(
                                dataset=name,
                                round=r,
                                search=s,
                                rep=rep,
                                fit=f,
                                sec=t,
                                clones=np.mean([l[0] for l in LOG]) if LOG else None,
                                late=np.mean([l[0] for l in LOG[-5:]]) if LOG else None,
                                unique=np.mean([l[1] for l in LOG]) if LOG else None,
                            )
                        )
                    LOG = None
                for k, v in keep.items():
                    setattr(self, k, v)
            return super()._evolve_tree(data, hc, rng)

    m = Probe(n_estimators=61, learning_rate=0.15 if reg else 0.1, max_nodes=15, random_state=0)
    m.fit(X, y)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(14) as ex:
        rows = [r for o in ex.map(job, T) for r in o]
    json.dump(rows, open(Path(__file__).with_name("search_quality.json"), "w"))
    import pandas as pd

    d = pd.DataFrame(rows)
    ref = d.groupby(["dataset", "round"]).fit.max().rename("top")
    d = d.join(ref, on=["dataset", "round"])
    d["share"] = 100 * d.fit / d.top
    t = d.groupby(["search", "dataset", "round"]).share.mean().unstack("round")
    g = t.groupby("search").mean().loc[list(S)]
    g["all"] = g.mean(axis=1)
    print("fitness in % of the best tree found by any search\n", g.round(1).to_string())
    w = d.groupby(["search", "dataset", "round"]).fit.mean().unstack("search")
    for a, b in (
        ("released", "random"),
        ("mutation 0.20", "released"),
        ("mutation 0.35", "released"),
        ("steps x3", "released"),
        ("mutation 0.20, steps x3", "released"),
        ("pop 30 x 29 gen", "released"),
        ("10x budget", "released"),
        ("10x budget", "random 10x"),
    ):
        print(a, ">", b, int((w[a] > w[b]).sum()), "/", len(w))
    print(
        d[d.clones.notna()]
        .groupby("search")[["clones", "late", "unique"]]
        .mean()
        .round(3)
        .to_string()
    )
    print(d.groupby("search").sec.median().round(3).to_dict())
