"""
Tuned Comparison of EvoGBM and miter, a Library with Random Oblique Splits
==========================================================================

miter 0.1.0 (https://github.com/misterekkk/miter) is gradient boosting whose nodes
also try random combinations of two or three features. It is compared with EvoGBM
under the protocol of run_tuned_comparison.py. The rules below were fixed before
miter was run on any benchmark dataset.

Data        The same 29 datasets, outer folds and inner folds.
EvoGBM      Not run again: its rows come from tuned_comparison_folds.jsonl.
miter       20 settings per outer fold: its library default first, then 19 random
            draws from the search space that miter publishes for TabArena
            (`generate_configs_miter_v12`). Only the learning rate range differs: it
            is 0.03 to 0.3, as for all other models here.
Training    Up to 1000 trees, early stopping after 30 rounds, one thread. The winner is
            refitted on the whole training fold with the mean number of trees of its
            three inner runs.
Categories  miter's native handling. Missing categories are a category of their own.
Data types  Numeric columns are passed as float64. miter 0.1.0 misreads float32 columns in
            tables that also have categorical ones. This showed up in a first run, which
            gave miter an R2 of -1.0 on Abalone, and was confirmed on synthetic data. That
            run was discarded and all folds were run again. Nothing else was changed.

Main question: does the test loss of EvoGBM differ from that of miter? One value per
dataset (log ratio of the mean fold losses) and one two-sided Wilcoxon test. Only
p < 0.05 counts as a difference, in either direction. Because miter was added after
the other three libraries, the report also gives Holm-corrected p-values over all
four comparisons.
Secondary: AUC, accuracy and R2, mean ranks of all five models, and times.
Everything else, such as the split by feature type, is exploratory. The result is
reported whatever it is.

    pip install miter==0.1.0
    python benchmarks/run_oblique_comparison.py --jobs 14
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
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.datasets_30 import load_all_datasets
from benchmarks.run_tuned_comparison import MAX_TREES, N_SETTINGS, PATIENCE, encode, loss_of

MODELS = ["EvoGBM", "miter", "LightGBM", "XGBoost", "CatBoost"]


def draw(rng: np.random.Generator) -> dict:
    """One random setting from miter's published search space."""
    def log_uniform(low, high):
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    def log_integer(low, high):
        return int(round(log_uniform(low, high)))

    def choice(*values):
        return values[rng.integers(len(values))]

    setting = {
        "learning_rate": log_uniform(0.03, 0.3), "grow_policy": choice("leafwise", "symmetric"),
        "min_data_in_leaf": log_integer(1, 64), "lambda_l2": log_uniform(1e-3, 10.0), "m_mult": choice(1, 2, 4),
        "feature_fraction": float(rng.uniform(0.5, 1.0)), "extra_trees": choice(False, True),
        "quantizer": choice("linear", "auto", "quantile"), "min_data_per_group": log_integer(2, 100),
        "cat_l2": log_uniform(5e-3, 10.0), "cat_smooth": log_uniform(1e-3, 100.0),
        "max_cat_to_onehot": log_integer(4, 64),
    }
    if setting["grow_policy"] == "leafwise":
        return {**setting, "num_leaves": log_integer(4, 128)}
    setting["max_depth"] = int(rng.integers(4, 9))
    if choice(False, True):
        setting.update(max_ctr_complexity="auto", ctr_n_permutations=choice(1, 4),
                       ctr_prior_weight=log_uniform(0.5, 5.0), ctr_model_size_reg=log_uniform(0.1, 2.0))
    return setting


def prepare(train: pd.DataFrame, other: pd.DataFrame, cat_cols: list) -> list[pd.DataFrame]:
    names = [train.columns[c] for c in cat_cols]
    frames = encode(train, [other], cat_cols, "text")
    for frame in frames:
        for name in frame.columns:
            frame[name] = frame[name].astype("category" if name in names else "float64")
    return frames


def fit(regression: bool, setting: dict, cat_cols: list, X, y, X_eval, y_eval=None, n_trees=None):
    """Fit with early stopping on (X_eval, y_eval), or `n_trees` rounds without it."""
    from miter import MiterClassifier, MiterRegressor

    stop = n_trees is None
    X, X_eval = prepare(X, X_eval, cat_cols)
    estimator = (MiterRegressor if regression else MiterClassifier)(
        n_estimators=MAX_TREES if stop else n_trees, early_stopping_rounds=PATIENCE if stop else None,
        n_jobs=1, random_state=42, **setting)
    estimator.fit(X, y, categorical_feature=list(cat_cols), **({"eval_set": [(X_eval, y_eval)]} if stop else {}))
    used = int(estimator.best_iteration_) if stop else n_trees
    if regression:
        return np.asarray(estimator.predict(X_eval), dtype=np.float64), used
    proba = np.clip(np.asarray(estimator.predict_proba(X_eval), dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return proba / proba.sum(axis=1, keepdims=True), used


_BUNDLES: dict = {}


def run_fold(slug: str, fold: int, n_settings: int) -> dict:
    """Tune, refit and score miter on one outer fold."""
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
    settings = [{}] + [draw(rng) for _ in range(n_settings - 1)]
    start = time.perf_counter()
    results = []
    for setting in settings:
        scores = []
        for a, b in inner:
            prediction, used = fit(regression, setting, cat_cols, X_train.iloc[a], y_train[a],
                                   X_train.iloc[b], y_train[b])
            scores.append((loss_of(y_train[b], prediction, regression), used))
        results.append(np.mean(scores, axis=0))
    best = int(np.argmin([r[0] for r in results]))
    n_trees = max(1, int(round(results[best][1])))
    prediction, _ = fit(regression, settings[best], cat_cols, X_train, y_train, X.iloc[test], n_trees=n_trees)

    out = {"slug": slug, "fold": fold, "model": "miter", "setting": settings[best], "picked": best, "trees": n_trees,
           "seconds": time.perf_counter() - start, "loss": loss_of(y[test], prediction, regression)}
    if regression:
        out["score"] = float(r2_score(y[test], prediction))
    else:
        out["accuracy"] = float(accuracy_score(y[test], prediction.argmax(axis=1)) * 100.0)
        out["score"] = float(roc_auc_score(y[test], prediction[:, 1])) if prediction.shape[1] == 2 else out["accuracy"]
    return out


def compare(loss: pd.DataFrame, other: str) -> dict:
    ratio = np.log(loss["EvoGBM"] / loss[other]).to_numpy()
    boot = np.random.default_rng(0).choice(ratio, (20000, len(ratio))).mean(axis=1)
    return {
        "against": other, "n": len(ratio), "better": int((ratio < 0).sum()),
        "mean_pct": float(100 * np.expm1(ratio.mean())), "median_pct": float(100 * np.expm1(np.median(ratio))),
        "interval_pct": [float(v) for v in 100 * np.expm1(np.percentile(boot, [2.5, 97.5]))],
        "p": float(wilcoxon(ratio).pvalue),
    }


def summarize(rows: list[dict], info: dict) -> dict:
    frame = pd.DataFrame(rows)
    table = {key: frame.pivot_table(index="slug", columns="model", values=key, aggfunc="mean").loc[list(info), MODELS]
             for key in ("loss", "score", "trees", "seconds")}
    tests = [compare(table["loss"], other) for other in MODELS[1:]]
    running = 0.0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        running = max(running, min(1.0, (len(tests) - i) * t["p"]))
        t["p_holm_4"] = running
    ranks = {}
    for group in ("all", "binary", "multiclass", "regression"):
        slugs = [s for s in info if group in ("all", info[s]["task"])]
        ranks[group] = {
            "loss": dict(zip(MODELS, rankdata(table["loss"].loc[slugs], axis=1).mean(axis=0).tolist())),
            "score": dict(zip(MODELS, rankdata(-table["score"].loc[slugs].round(4), axis=1).mean(axis=0).tolist())),
        }
    return {"tests": tests, "ranks": ranks, "table": {k: v.to_dict("index") for k, v in table.items()}}


def to_markdown(summary: dict, info: dict) -> str:
    main_test = summary["tests"][0]
    low, high = main_test["interval_pct"]
    lines = ["# Comparison with Random Oblique Splits", "",
             f"EvoGBM against miter 0.1.0 on {len(info)} datasets: 5 outer folds, {N_SETTINGS} settings per fold, up to "
             f"{MAX_TREES} trees with early stopping. The protocol is in `run_oblique_comparison.py`. The rows of the other "
             "models come from `tuned_comparison_folds.jsonl`.", "", "## Main question: test loss", "",
             f"EvoGBM has the lower loss on {main_test['better']} of {main_test['n']} datasets. Mean change "
             f"{main_test['mean_pct']:+.1f}% (95% interval {low:+.1f}% to {high:+.1f}%), median {main_test['median_pct']:+.1f}%, "
             f"p = {main_test['p']:.4f}. Negative changes mean that EvoGBM has the lower loss.", "",
             "With all four libraries as one family of tests:", "",
             "| Library | EvoGBM better | Mean change | Median change | p | Holm p (4 tests) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for t in summary["tests"]:
        lines.append(f"| {t['against']} | {t['better']} of {t['n']} | {t['mean_pct']:+.1f}% | {t['median_pct']:+.1f}% "
                     f"| {t['p']:.4f} | {t['p_holm_4']:.4f} |")
    lines += ["", "## Mean ranks", "", "| Group | Measure | " + " | ".join(MODELS) + " |", "| --- | --- |" + " ---: |" * len(MODELS)]
    for group, measures in summary["ranks"].items():
        for measure, r in measures.items():
            label = "loss" if measure == "loss" else "AUC / accuracy / R²"
            lines.append(f"| {group} | {label} | " + " | ".join(f"{r[m]:.2f}" for m in MODELS) + " |")
    for key, title, digits in (("loss", "Test loss (log-loss or RMSE)", 4), ("score", "AUC, accuracy (%) or R²", 4),
                               ("trees", "Trees after tuning", 0), ("seconds", "Tuning and refit per fold (s, one thread)", 0)):
        lines += ["", f"## {title}", "", "| Dataset | " + " | ".join(MODELS) + " |", "| --- |" + " ---: |" * len(MODELS)]
        for slug, row in summary["table"][key].items():
            lines.append(f"| {info[slug]['name']} | " + " | ".join(f"{row[m]:.{digits}f}" for m in MODELS) + " |")
    return "\n".join(lines) + "\n"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def main():
    parser = argparse.ArgumentParser(description="Tuned comparison of EvoGBM and miter on 29 datasets")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--settings", type=int, default=N_SETTINGS, help="fewer settings for a quick trial")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    bundles = [b for b in load_all_datasets() if b.task != "ablation"]
    info = {b.slug: {"name": b.short_name, "task": b.task} for b in bundles}
    # Long jobs first, so that no worker is left alone at the end
    size = {b.slug: b.X_df.size * (len(np.unique(b.y)) if b.task == "multiclass" else 1) for b in bundles}
    jobs = sorted(((s, f) for s in info for f in range(5)), key=lambda j: -size[j[0]])
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "oblique_comparison_folds.jsonl"
    rows = read_rows(log)
    done = {(r["slug"], r["fold"]) for r in rows}
    with ProcessPoolExecutor(args.jobs) as pool, open(log, "a", encoding="utf-8") as sink:
        futures = [pool.submit(run_fold, *job, args.settings) for job in jobs if job not in done]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            sink.write(json.dumps(rows[-1]) + "\n")
            sink.flush()
            if i % 10 == 0:
                print(f"{i}/{len(futures)}", flush=True)
    rows += read_rows(Path(__file__).parent / "tuned_comparison_folds.jsonl")
    summary = summarize(rows, info)
    (args.out / "oblique_comparison.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    report = to_markdown(summary, info)
    (args.out / "oblique_comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
