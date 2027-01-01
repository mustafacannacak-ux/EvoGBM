"""
Search Ablation: Two-Feature Splits and Genetic Search
======================================================

Runs a 2 x 2 design on the 30 benchmark datasets:

  - splits: two features (`oblique=True`) or one (`oblique=False`)
  - search: genetic (60 trees, 15 generations) or random. Random search draws
    all its trees from the distribution of the initial population and keeps the
    best one. It gets as many fitness evaluations per tree as the genetic search.

Everything else follows run_30dataset_benchmarks.py. Each seed sets both the
5-fold split and the model, so seed 42 repeats the published EvoGBM scores.

With a fixed 30 trees, a search that fits each tree better also learns faster, so
part of its advantage may disappear with more trees. `--early-stopping` therefore
lets every variant use up to 300 trees and stops on 20% of the training fold.

The pooled comparison uses log-loss for classification and RMSE for regression,
averaged over folds and seeds, with one value per dataset.

    python benchmarks/run_search_ablation.py
    python benchmarks/run_search_ablation.py --early-stopping
    python benchmarks/run_search_ablation.py --seeds 42 --out part42.json   # split the work
    python benchmarks/run_search_ablation.py --merge part42.json part43.json
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.datasets_30 import load_all_datasets
from evogbm import EvoGBMClassifier, EvoGBMRegressor

POPULATION, GENERATIONS, ELITES = 60, 15, 6
# Elites keep their fitness, so later generations only evaluate the other trees
EVALUATIONS = POPULATION + (GENERATIONS - 1) * (POPULATION - ELITES)

GENETIC = {"population_size": POPULATION, "generations": GENERATIONS}
RANDOM = {"population_size": EVALUATIONS, "generations": 1}
VARIANTS = {
    "genetic, two features": {**GENETIC, "oblique": True},
    "genetic, one feature": {**GENETIC, "oblique": False},
    "random, two features": {**RANDOM, "oblique": True},
    "random, one feature": {**RANDOM, "oblique": False},
}
COMPARISONS = [
    ("genetic, two features", "genetic, one feature"),
    ("random, two features", "random, one feature"),
    ("genetic, two features", "random, two features"),
    ("genetic, one feature", "random, one feature"),
]
# Scores shown per dataset, as in the main benchmark
MAIN_SCORE = {"binary": "auc", "ablation": "auc", "multiclass": "accuracy", "regression": "r2"}


def evaluate(bundle, seed: int, early_stopping: bool) -> dict:
    X, y = bundle.X_df, bundle.y
    regression = bundle.task == "regression"
    splitter = (KFold if regression else StratifiedKFold)(n_splits=5, shuffle=True, random_state=seed)
    folds = {name: [] for name in VARIANTS}
    for train, test in splitter.split(X, y):
        fit_options = {}
        if early_stopping:
            train, held_out = train_test_split(
                train, test_size=0.2, random_state=seed, stratify=None if regression else y[train]
            )
            fit_options = {"eval_set": (X.iloc[held_out], y[held_out]), "early_stopping_rounds": 20}
        for name, options in VARIANTS.items():
            model = (EvoGBMRegressor if regression else EvoGBMClassifier)(
                n_estimators=300 if early_stopping else 30, learning_rate=0.15 if regression else 0.10,
                max_nodes=25 if regression else 15, cat_features=bundle.cat_cols, random_state=seed, **options,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X.iloc[train], y[train], **fit_options)
                prediction = model.predict(X.iloc[test])
            n_rounds = model.best_iteration_ or 30
            scores = {"rounds": n_rounds, "train_loss": float(model.train_loss_history_[n_rounds - 1])}
            if regression:
                scores["r2"] = r2_score(y[test], prediction)
                scores["loss"] = float(np.sqrt(mean_squared_error(y[test], prediction)))
            else:
                proba = model.predict_proba(X.iloc[test]).astype(np.float64)
                proba /= proba.sum(axis=1, keepdims=True)
                scores["loss"] = log_loss(y[test], proba, labels=np.unique(y))
                scores["accuracy"] = accuracy_score(y[test], prediction) * 100.0
                if proba.shape[1] == 2:
                    scores["auc"] = roc_auc_score(y[test], proba[:, 1])
                else:
                    scores["f1"] = f1_score(y[test], prediction, average="macro")
            folds[name].append(scores)
    return {name: {k: float(np.mean([f[k] for f in rows])) for k in rows[0]} for name, rows in folds.items()}


def run(seeds: list[int], slugs: list[str] | None, early_stopping: bool) -> dict:
    runs = {}
    for bundle in load_all_datasets():
        if slugs and bundle.slug not in slugs:
            continue
        start = time.perf_counter()
        runs[bundle.slug] = {
            "name": bundle.short_name, "task": bundle.task,
            "seeds": {str(seed): evaluate(bundle, seed, early_stopping) for seed in seeds},
        }
        print(f"{bundle.short_name:22s} {time.perf_counter() - start:6.1f}s", flush=True)
    return runs


def merge(parts: list[dict]) -> dict:
    merged = {}
    for part in parts:
        for slug, data in part.items():
            merged.setdefault(slug, {**data, "seeds": {}})["seeds"].update(data["seeds"])
    return merged


def seed_mean(data: dict, variant: str, key: str) -> float:
    return float(np.mean([scores[variant][key] for scores in data["seeds"].values()]))


def compare(runs: dict, first: str, second: str, key: str) -> dict:
    """Relative change of a loss (negative: `first` is better), one value per dataset."""
    ratio = np.array([np.log(seed_mean(d, first, key) / seed_mean(d, second, key)) for d in runs.values()])
    return {
        "first": first, "second": second, "n": len(ratio), "first_better": int((ratio < 0).sum()),
        "mean_change_pct": float(100.0 * np.expm1(ratio.mean())),
        "median_change_pct": float(100.0 * np.expm1(np.median(ratio))),
        "p_two_sided": float(wilcoxon(ratio).pvalue) if len(ratio) > 5 else None,
    }


def holm(rows: list[dict]) -> None:
    order = sorted(rows, key=lambda r: r["p_two_sided"])
    running = 0.0
    for i, row in enumerate(order):
        running = max(running, min(1.0, (len(rows) - i) * row["p_two_sided"]))
        row["p_holm"] = running


def summarize(runs: dict) -> dict:
    """Pooled comparisons on the 29 benchmark datasets; Rotated Diagonal is built for two-feature splits."""
    pool = {slug: d for slug, d in runs.items() if d["task"] != "ablation"}
    out = {"evaluations_per_tree": EVALUATIONS}
    for key in ("loss", "train_loss"):
        out[key] = [compare(pool, a, b, key) for a, b in COMPARISONS]
        if all(r["p_two_sided"] is not None for r in out[key]):
            holm(out[key])
    return out


def to_markdown(runs: dict, summary: dict, early_stopping: bool) -> str:
    n_seeds = len(next(iter(runs.values()))["seeds"])
    lines = [
        "# Search Ablation", "",
        f"Means over {n_seeds} repetitions of 5-fold cross-validation. Both searches use "
        f"{summary['evaluations_per_tree']} fitness evaluations per tree.",
        "Up to 300 trees, stopped on 20% of the training fold." if early_stopping else "30 trees per class and model.",
    ]
    for key, title in (("loss", "Test loss"), ("train_loss", "Final training loss")):
        lines += ["", f"## {title}, {summary[key][0]['n']} datasets", "",
                  "| First | Second | First is better | Mean change | Median change | p | Holm p |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in summary[key]:
            lines.append(f"| {r['first']} | {r['second']} | {r['first_better']} of {r['n']} "
                         f"| {r['mean_change_pct']:+.2f}% | {r['median_change_pct']:+.2f}% "
                         f"| {r['p_two_sided']:.4f} | {r['p_holm']:.4f} |")
    lines += ["", "Changes are relative to the second variant; negative means the first one has the lower loss.",
              "Test loss is log-loss for classification and RMSE for regression.", "", "## Scores per dataset", "",
              "| Dataset | Score | " + " | ".join(VARIANTS) + " |", "| --- | --- |" + " ---: |" * len(VARIANTS)]
    if early_stopping:
        used = [np.median([seed_mean(d, v, "rounds") for d in runs.values()]) for v in VARIANTS]
        lines.append("| *Median rounds* | | " + " | ".join(f"{u:.0f}" for u in used) + " |")
    for d in runs.values():
        key = MAIN_SCORE[d["task"]]
        digits = 2 if key == "accuracy" else 4
        label = {"auc": "AUC", "accuracy": "Accuracy (%)", "r2": "R²"}[key]
        lines.append(f"| {d['name']} | {label} | "
                     + " | ".join(f"{seed_mean(d, v, key):.{digits}f}" for v in VARIANTS) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Two-feature splits and genetic search against simpler variants")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--datasets", nargs="+", help="dataset slugs, default all")
    parser.add_argument("--early-stopping", action="store_true", help="up to 300 trees instead of 30")
    parser.add_argument("--out", type=Path, help="write the raw runs to this file and skip the report")
    parser.add_argument("--merge", nargs="+", type=Path, help="build the report from files written with --out")
    args = parser.parse_args()

    if args.merge:
        runs = merge([json.loads(p.read_text(encoding="utf-8")) for p in args.merge])
    else:
        runs = run(args.seeds, args.datasets, args.early_stopping)
    if args.out:
        args.out.write_text(json.dumps(runs, indent=1), encoding="utf-8")
        return
    summary = summarize(runs)
    here = Path(__file__).parent
    name = "search_ablation_early_stopping" if args.early_stopping else "search_ablation_results"
    (here / f"{name}.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=1), encoding="utf-8")
    report = to_markdown(runs, summary, args.early_stopping)
    (here / f"{name}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
