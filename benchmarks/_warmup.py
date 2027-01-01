"""
Warm-up shared by the timing benchmarks.

Every code path that is timed later has to run once before the clock starts:
Numba compiles a kernel on its first call, and the baseline libraries load and
start their thread pools on their first fit. Without this, those one-off costs
end up in the first fold of whichever dataset happens to come first.
"""

import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from evogbm import EvoGBMClassifier, EvoGBMRegressor


def warm_up_models():
    """Fit and predict once with every model on every task type, with and without categoricals."""
    rng = np.random.default_rng(0)
    X_num = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd")).astype(np.float32)
    X_cat = X_num.assign(e=rng.choice(["x", "y", "z"], size=300))
    targets = {
        "binary": (X_num["a"] > 0).astype(int).to_numpy(),
        "multiclass": np.digitize(X_num["a"], [-0.5, 0.5]),
        "regression": X_num["a"].to_numpy(),
    }
    small = {"n_estimators": 2, "population_size": 10, "generations": 2, "random_state": 0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for task, y in targets.items():
            is_reg = task == "regression"
            baselines = [
                (DecisionTreeRegressor if is_reg else DecisionTreeClassifier)(max_depth=3),
                (XGBRegressor if is_reg else XGBClassifier)(n_estimators=2),
                (LGBMRegressor if is_reg else LGBMClassifier)(n_estimators=2, verbose=-1),
                (CatBoostRegressor if is_reg else CatBoostClassifier)(iterations=2, verbose=0),
            ]
            for model in baselines:
                model.fit(X_num, y).predict(X_num)
            for X in (X_num, X_cat):
                for oblique in (True, False):
                    evo = (EvoGBMRegressor if is_reg else EvoGBMClassifier)(**small, oblique=oblique)
                    evo.fit(X, y).predict(X)
