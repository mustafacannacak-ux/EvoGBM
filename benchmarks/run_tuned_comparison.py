"""
Tuned Comparison of EvoGBM, LightGBM, XGBoost and CatBoost
==========================================================

The protocol below was fixed before the first run on the benchmark datasets.

Data        The 29 datasets of run_30dataset_benchmarks.py (without Rotated Diagonal).
Outer loop  The same 5 folds as the main benchmark (random_state=42).
Tuning      20 settings per model and outer fold: the library defaults of this
            benchmark first, then 19 random draws from the spaces in `draw`.
            Every setting is scored by 3-fold cross-validation inside the training
            fold, with up to 1000 trees and early stopping after 30 rounds.
Selection   Lowest mean validation loss: log-loss for classification, RMSE for
            regression. The winner is refitted on the whole training fold with the
            mean number of trees of its three inner runs. CatBoost builds different
            first trees for different tree limits, so its refit keeps the limit of
            1000 and drops the surplus trees.
Categories  CatBoost and EvoGBM use their own encoding. For LightGBM and XGBoost,
            native handling or ordinal codes is part of the search.
Threads     One per model; folds run in parallel. Times are only a rough guide.

Main question: is the test loss of EvoGBM lower than that of each library? One
value per dataset (log ratio of the mean fold losses), two-sided Wilcoxon tests,
Holm correction over the three libraries. Only Holm p < 0.05 counts as a difference.
Secondary: AUC, accuracy and R2 as in the main benchmark, and mean ranks.
Everything else is exploratory.

    python benchmarks/run_tuned_comparison.py --jobs 14
"""

# ruff: noqa: E402 (the thread settings must come before the imports)
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.datasets_30 import load_all_datasets

MODELS = ["EvoGBM", "LightGBM", "XGBoost", "CatBoost"]
N_SETTINGS, MAX_TREES, PATIENCE = 20, 1000, 30


def draw(model: str, regression: bool, rng: np.random.Generator) -> dict:
    """One random setting."""
    def log_uniform(low, high):
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    setting = {"learning_rate": log_uniform(0.03, 0.3)}
    if model == "EvoGBM":
        return {**setting, "max_nodes": int(rng.choice([7, 15, 31, 63])),
                "lambda_reg": log_uniform(0.1, 10.0), "gamma": log_uniform(0.005, 0.5)}
    if model == "CatBoost":
        return {**setting, "depth": int(rng.integers(2, 9)), "l2_leaf_reg": log_uniform(0.5, 20.0),
                "random_strength": log_uniform(0.1, 10.0), "bagging_temperature": float(rng.uniform(0.0, 1.0))}
    setting.update(reg_lambda=log_uniform(0.01, 10.0), subsample=float(rng.uniform(0.6, 1.0)),
                   colsample_bytree=float(rng.uniform(0.5, 1.0)), native=bool(rng.integers(0, 2)))
    if model == "LightGBM":
        return {**setting, "num_leaves": int(round(log_uniform(4, 64))), "subsample_freq": 1,
                "min_child_samples": int(round(log_uniform(3, 50)))}
    return {**setting, "max_depth": int(rng.integers(2, 9)), "min_child_weight": log_uniform(0.3, 20.0)}


def default_setting(model: str, regression: bool) -> dict:
    rate = {"learning_rate": 0.15 if regression else 0.10}
    return {**rate, **{
        "EvoGBM": {"max_nodes": 25 if regression else 15},
        "LightGBM": {"max_depth": 4, "native": False},
        "XGBoost": {"max_depth": 4, "native": False},
        "CatBoost": {"depth": 4},
    }[model]}


def encode(train: pd.DataFrame, others: list[pd.DataFrame], cat_cols: list, mode: str) -> list[pd.DataFrame]:
    """Training-fold encoding of the categorical columns for the three libraries."""
    frames = [f.copy() for f in (train, *others)]
    if not cat_cols:
        return frames
    names = [train.columns[c] for c in cat_cols]
    text = [f[names].astype(object).where(f[names].notna(), "missing").astype(str) for f in frames]
    if mode == "text":
        codes = text
    else:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(text[0])
        codes = [pd.DataFrame(encoder.transform(t), columns=names, index=t.index) for t in text]
        if mode == "native":
            codes = [
                c.apply(lambda s, n=i: pd.Categorical.from_codes(
                    s.astype(int), categories=range(len(encoder.categories_[names.index(s.name)]))))
                for i, c in enumerate(codes)
            ]
    for frame, code in zip(frames, codes):
        for name in names:
            frame[name] = code[name]
    return frames


def build(model: str, regression: bool, setting: dict, n_trees: int, early_stopping: bool, cat_cols: list):
    setting = {k: v for k, v in setting.items() if k != "native"}
    if model == "EvoGBM":
        from evogbm import EvoGBMClassifier, EvoGBMRegressor
        return (EvoGBMRegressor if regression else EvoGBMClassifier)(
            n_estimators=n_trees, cat_features=cat_cols, random_state=42, **setting)
    if model == "LightGBM":
        from lightgbm import LGBMClassifier, LGBMRegressor
        return (LGBMRegressor if regression else LGBMClassifier)(
            n_estimators=n_trees, random_state=42, n_jobs=1, verbose=-1, **setting)
    if model == "XGBoost":
        from xgboost import XGBClassifier, XGBRegressor
        return (XGBRegressor if regression else XGBClassifier)(
            n_estimators=n_trees, random_state=42, n_jobs=1, tree_method="hist", enable_categorical=True,
            early_stopping_rounds=PATIENCE if early_stopping else None, **setting)
    from catboost import CatBoostClassifier, CatBoostRegressor
    return (CatBoostRegressor if regression else CatBoostClassifier)(
        iterations=n_trees, random_seed=42, thread_count=1, verbose=0, allow_writing_files=False,
        cat_features=cat_cols or None, **setting)


def fit(model: str, regression: bool, setting: dict, cat_cols: list, X, y, X_eval, y_eval=None, n_trees=None):
    """Fit with early stopping on (X_eval, y_eval), or `n_trees` rounds without it.

    Returns the predictions for X_eval and the number of trees.
    """
    stop = n_trees is None
    if model != "EvoGBM":
        mode = "text" if model == "CatBoost" else "native" if setting.get("native") else "ordinal"
        X, X_eval = encode(X, [X_eval], cat_cols, mode)
    cut = not stop and model == "CatBoost"
    estimator = build(model, regression, setting, MAX_TREES if stop or cut else n_trees, stop, cat_cols)
    options = {}
    if stop:
        pair = (X_eval, y_eval)
        if model == "LightGBM":
            from lightgbm import early_stopping
            options = {"eval_set": [pair], "callbacks": [early_stopping(PATIENCE, verbose=False)]}
        else:
            options = {"eval_set": pair if model != "XGBoost" else [pair]}
            if model == "XGBoost":
                options["verbose"] = False
            else:
                options["early_stopping_rounds"] = PATIENCE
    estimator.fit(X, y, **options)
    if cut:
        estimator.shrink(n_trees)
    used = n_trees
    if stop:
        used = {"EvoGBM": lambda: estimator.best_iteration_, "LightGBM": lambda: estimator.best_iteration_,
                "XGBoost": lambda: estimator.best_iteration + 1, "CatBoost": lambda: estimator.best_iteration_ + 1}[model]()
    if regression:
        return np.asarray(estimator.predict(X_eval), dtype=np.float64), used
    proba = np.clip(np.asarray(estimator.predict_proba(X_eval), dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return proba / proba.sum(axis=1, keepdims=True), used


def loss_of(y, prediction, regression: bool) -> float:
    if regression:
        return float(np.sqrt(mean_squared_error(y, prediction)))
    return float(log_loss(y, prediction, labels=np.arange(prediction.shape[1])))


_BUNDLES: dict = {}


def run_fold(slug: str, fold: int, model: str, n_settings: int) -> dict:
    """Tune, refit and score one model on one outer fold."""
    warnings.filterwarnings("ignore")
    if not _BUNDLES:
        _BUNDLES.update({b.slug: b for b in load_all_datasets()})
    bundle = _BUNDLES[slug]
    X, y, cat_cols = bundle.X_df, bundle.y, list(bundle.cat_cols)
    regression = bundle.task == "regression"
    splitter = KFold if regression else StratifiedKFold
    train, test = list(splitter(5, shuffle=True, random_state=42).split(X, y))[fold]
    X_train, y_train = X.iloc[train].reset_index(drop=True), y[train]
    inner = list(splitter(3, shuffle=True, random_state=1000 + fold).split(X_train, y_train))

    rng = np.random.default_rng([42, fold])
    settings = [default_setting(model, regression)] + [draw(model, regression, rng) for _ in range(n_settings - 1)]
    start = time.perf_counter()
    results = []
    for setting in settings:
        scores = []
        for a, b in inner:
            prediction, used = fit(model, regression, setting, cat_cols, X_train.iloc[a], y_train[a],
                                   X_train.iloc[b], y_train[b])
            scores.append((loss_of(y_train[b], prediction, regression), used))
        results.append(np.mean(scores, axis=0))
    best = int(np.argmin([r[0] for r in results]))
    n_trees = max(1, int(round(results[best][1])))
    prediction, _ = fit(model, regression, settings[best], cat_cols, X_train, y_train, X.iloc[test], n_trees=n_trees)

    out = {"slug": slug, "fold": fold, "model": model, "setting": settings[best], "picked": best, "trees": n_trees,
           "seconds": time.perf_counter() - start, "loss": loss_of(y[test], prediction, regression)}
    if regression:
        out["score"] = float(r2_score(y[test], prediction))
    else:
        out["accuracy"] = float(accuracy_score(y[test], prediction.argmax(axis=1)) * 100.0)
        out["score"] = float(roc_auc_score(y[test], prediction[:, 1])) if prediction.shape[1] == 2 else out["accuracy"]
    return out


def summarize(rows: list[dict], info: dict) -> dict:
    frame = pd.DataFrame(rows)
    table = {key: frame.pivot_table(index="slug", columns="model", values=key, aggfunc="mean").loc[list(info), MODELS]
             for key in ("loss", "score", "trees", "seconds")}
    tests = []
    for other in MODELS[1:]:
        ratio = np.log(table["loss"]["EvoGBM"] / table["loss"][other]).to_numpy()
        boot = np.random.default_rng(0).choice(ratio, (20000, len(ratio))).mean(axis=1)
        tests.append({
            "against": other, "n": len(ratio), "better": int((ratio < 0).sum()),
            "mean_pct": float(100 * np.expm1(ratio.mean())), "median_pct": float(100 * np.expm1(np.median(ratio))),
            "interval_pct": [float(v) for v in 100 * np.expm1(np.percentile(boot, [2.5, 97.5]))],
            "p": float(wilcoxon(ratio).pvalue),
        })
    running = 0.0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        running = max(running, min(1.0, (len(tests) - i) * t["p"]))
        t["p_holm"] = running
    ranks = {}
    for group in ("all", "binary", "multiclass", "regression"):
        slugs = [s for s in info if group in ("all", info[s]["task"])]
        ranks[group] = {
            "loss": dict(zip(MODELS, rankdata(table["loss"].loc[slugs], axis=1).mean(axis=0).tolist())),
            "score": dict(zip(MODELS, rankdata(-table["score"].loc[slugs].round(4), axis=1).mean(axis=0).tolist())),
        }
    return {"tests": tests, "ranks": ranks, "table": {k: v.to_dict("index") for k, v in table.items()}}


def to_markdown(summary: dict, info: dict) -> str:
    lines = ["# Tuned Comparison", "",
             f"{len(info)} datasets, 5 outer folds, {N_SETTINGS} settings per model and fold, up to {MAX_TREES} trees with early "
             "stopping. The protocol is in `run_tuned_comparison.py`.", "", "## Test loss of EvoGBM against each library", "",
             "| Library | EvoGBM better | Mean change | 95% interval | Median change | p | Holm p |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for t in summary["tests"]:
        low, high = t["interval_pct"]
        lines.append(f"| {t['against']} | {t['better']} of {t['n']} | {t['mean_pct']:+.1f}% | {low:+.1f}% to {high:+.1f}% "
                     f"| {t['median_pct']:+.1f}% | {t['p']:.4f} | {t['p_holm']:.4f} |")
    lines += ["", "Negative changes mean that EvoGBM has the lower loss.", "", "## Mean ranks", "",
              "| Group | Measure | " + " | ".join(MODELS) + " |", "| --- | --- |" + " ---: |" * 4]
    for group, measures in summary["ranks"].items():
        for measure, r in measures.items():
            label = "loss" if measure == "loss" else "AUC / accuracy / R²"
            lines.append(f"| {group} | {label} | " + " | ".join(f"{r[m]:.2f}" for m in MODELS) + " |")
    for key, title, digits in (("loss", "Test loss (log-loss or RMSE)", 4), ("score", "AUC, accuracy (%) or R²", 4),
                               ("trees", "Trees after tuning", 0), ("seconds", "Tuning and refit per fold (s, one thread)", 0)):
        lines += ["", f"## {title}", "", "| Dataset | " + " | ".join(MODELS) + " |", "| --- |" + " ---: |" * 4]
        for slug, row in summary["table"][key].items():
            lines.append(f"| {info[slug]['name']} | " + " | ".join(f"{row[m]:.{digits}f}" for m in MODELS) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Tuned comparison with early stopping on 29 datasets")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--settings", type=int, default=N_SETTINGS, help="fewer settings for a quick trial")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    bundles = [b for b in load_all_datasets() if b.task != "ablation" and (not args.datasets or b.slug in args.datasets)]
    info = {b.slug: {"name": b.short_name, "task": b.task} for b in bundles}
    # Long jobs first, so that no worker is left alone at the end
    size = {b.slug: len(b.y) * (len(np.unique(b.y)) if b.task == "multiclass" else 1) for b in bundles}
    jobs = sorted(((s, f, m) for s in info for f in range(5) for m in MODELS),
                  key=lambda j: (j[2] not in ("EvoGBM", "CatBoost"), -size[j[0]]))
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "tuned_comparison_folds.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    done = {(r["slug"], r["fold"], r["model"]) for r in rows}
    with ProcessPoolExecutor(args.jobs) as pool, open(log, "a", encoding="utf-8") as sink:
        futures = [pool.submit(run_fold, *job, args.settings) for job in jobs if job not in done]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            sink.write(json.dumps(rows[-1]) + "\n")
            sink.flush()
            if i % 20 == 0:
                print(f"{i}/{len(futures)}", flush=True)
    rows = [r for r in rows if r["slug"] in info]
    summary = summarize(rows, info)
    (args.out / "tuned_comparison.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    report = to_markdown(summary, info)
    (args.out / "tuned_comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
