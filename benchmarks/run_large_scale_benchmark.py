"""
Large-Scale CPU Benchmark (about 500,000 rows)
==============================================

Compares EvoGBM (full data, row subsampling, GOSS) with LightGBM, XGBoost and
CatBoost on three public tables:

  - Forest Covertype: 581,012 x 54, 7 classes
  - HIGGS (OpenML 42769): stratified 500,000-row sample of 1,000,000 rows, 28 features
  - MSLR-WEB10K (OpenML 45579): stratified 500,000-row sample of 1,200,192 rows,
    136 features, relevance grade 0-4 as a 5-class target, `query_id` dropped

The row sample is fixed. Each seed then draws its own stratified 80/20 split and
is also the random state of every model. Scores are means over the seeds, times
are medians. Nothing else should be running on the machine.

The first run downloads about 373 MB into the scikit-learn data directory
(`--data-dir` changes it) and checks the SHA-256 of every file. Reading the
OpenML files needs `pyarrow`.

    python benchmarks/run_large_scale_benchmark.py
    python benchmarks/run_large_scale_benchmark.py --rows 20000 --seeds 42 --out trial

Writes `large_scale_results.json` and `large_scale_results.md`.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import urllib.request
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.datasets import get_data_home
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks._warmup import warm_up_models
from evogbm import EvoGBMClassifier

SAMPLE_SEED = 42
SAMPLE_ROWS = 500_000

DATASETS = {
    "covertype": {
        "name": "Forest Covertype",
        "file": "covtype.data.gz",
        "url": "https://ndownloader.figshare.com/files/5976039",
        "sha256": "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771",
    },
    "higgs": {
        "name": "HIGGS",
        "file": "dataset_42769.pq",
        "url": "https://data.openml.org/datasets/0004/42769/dataset_42769.pq",
        "sha256": "3b3dc3f6e17182eb9e5cee9548375d69564696344f4da74e24ac1cc18585bba9",
        "target": "target",
    },
    "mslr": {
        "name": "MSLR-WEB10K",
        "file": "dataset_45579.pq",
        "url": "https://data.openml.org/datasets/0004/45579/dataset_45579.pq",
        "sha256": "5d9a3e69261d5de1536ab04ed36a04ac37d3a1c8eefd38e988d0dda010dff745",
        "target": "relevance",
        "drop": ["query_id"],
    },
}


def fetch(spec: dict, data_dir: Path) -> Path:
    """Path of the dataset file, downloaded if missing; raises if its checksum is wrong."""
    path = data_dir / spec["file"]
    if not path.exists():
        print(f"Downloading {spec['url']}")
        data_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(spec["url"], partial)
        partial.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise RuntimeError(f"{path} has SHA-256 {digest}, expected {spec['sha256']}")
    return path


def load(slug: str, data_dir: Path, rows: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Features as a C-ordered float32 matrix and labels 0..C-1, after row sampling."""
    spec = DATASETS[slug]
    path = fetch(spec, data_dir)
    if slug == "covertype":
        table = pd.read_csv(path, header=None)
        target, features = table.iloc[:, -1], table.iloc[:, :-1]
    else:
        table = pd.read_parquet(path)
        target, features = table[spec["target"]], table.drop(columns=[spec["target"], *spec.get("drop", [])])
    y = np.unique(target.astype(int).to_numpy(), return_inverse=True)[1]
    X = np.ascontiguousarray(features.to_numpy(dtype=np.float32))

    limit = rows or (len(y) if slug == "covertype" else SAMPLE_ROWS)
    if limit < len(y):
        keep, _ = train_test_split(
            np.arange(len(y)), train_size=limit, stratify=y, random_state=SAMPLE_SEED
        )
        X, y = X[keep], y[keep]
    return X, y


def make_models(seed: int) -> dict:
    """All models: 30 rounds, learning rate 0.10, library defaults for the thread count."""
    evo = {
        "n_estimators": 30, "learning_rate": 0.10, "max_nodes": 15,
        "population_size": 60, "generations": 15, "random_state": seed,
    }
    return {
        "LightGBM": LGBMClassifier(
            n_estimators=30, max_depth=4, learning_rate=0.10, random_state=seed, verbose=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=30, max_depth=4, learning_rate=0.10, tree_method="hist", random_state=seed
        ),
        "CatBoost": CatBoostClassifier(
            iterations=30, depth=4, learning_rate=0.10, random_seed=seed, verbose=0,
            allow_writing_files=False,
        ),
        "EvoGBM (subsample 5%)": EvoGBMClassifier(**evo, subsample=0.05),
        "EvoGBM (GOSS 15%)": EvoGBMClassifier(**evo, goss=True, top_rate=0.10, other_rate=0.05),
        "EvoGBM (full)": EvoGBMClassifier(**evo),
    }


def evaluate(model, X_tr, y_tr, X_te, y_te) -> dict:
    start = time.perf_counter()
    model.fit(X_tr, y_tr)
    fitted = time.perf_counter()
    proba = model.predict_proba(X_te)
    done = time.perf_counter()

    labels = proba.argmax(axis=1)
    binary = proba.shape[1] == 2
    return {
        "fit_s": fitted - start,
        "predict_s": done - fitted,
        "accuracy": accuracy_score(y_te, labels) * 100.0,
        "f1": f1_score(y_te, labels, average="binary" if binary else "macro"),
        "auc": roc_auc_score(y_te, proba[:, 1]) if binary
        else roc_auc_score(y_te, proba, multi_class="ovr", average="macro"),
    }


def run_dataset(slug: str, data_dir: Path, rows: int | None, seeds: list[int]) -> dict:
    X, y = load(slug, data_dir, rows)
    runs: dict[str, list[dict]] = {name: [] for name in make_models(0)}
    print(f"\n{DATASETS[slug]['name']}: {X.shape[0]:,} x {X.shape[1]}, {y.max() + 1} classes")

    for round_idx, seed in enumerate(seeds):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        models = make_models(seed)
        if round_idx == 0:
            # One untimed pass per configuration on a small part of this table
            part = np.random.default_rng(0).choice(len(y_tr), min(10_000, len(y_tr)), replace=False)
            part = np.union1d(part, np.unique(y_tr, return_index=True)[1])
            for model in make_models(seed).values():
                model.fit(X_tr[part], y_tr[part]).predict_proba(X_te)
        for name, model in models.items():
            result = evaluate(model, X_tr, y_tr, X_te, y_te)
            runs[name].append(result)
            print(
                f"  seed {seed} {name:22s} fit {result['fit_s']:8.3f}s  pred {result['predict_s']:.3f}s  "
                f"acc {result['accuracy']:.2f}  f1 {result['f1']:.4f}  auc {result['auc']:.4f}",
                flush=True,
            )

    return {
        "name": DATASETS[slug]["name"],
        "n_rows": len(y),
        "n_features": X.shape[1],
        "n_classes": int(y.max()) + 1,
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "runs": runs,
        "summary": {name: summarize(results) for name, results in runs.items()},
    }


def summarize(results: list[dict]) -> dict:
    """Median for times, mean and sample standard deviation for scores."""
    out = {}
    for key in results[0]:
        values = np.array([r[key] for r in results])
        if key.endswith("_s"):
            out[key] = float(np.median(values))
        else:
            out[key] = float(values.mean())
            out[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return out


def to_markdown(payload: dict) -> str:
    seeds = payload["seeds"]
    lines = [
        "# Large-Scale CPU Benchmark",
        "",
        f"{len(seeds)} stratified 80/20 splits (seeds {', '.join(map(str, seeds))}). "
        "Scores: mean ± standard deviation. Times: median, in seconds.",
        "",
        "Versions: " + ", ".join(f"{k} {v}" for k, v in payload["versions"].items()) + ".",
    ]
    for data in payload["datasets"].values():
        f1, auc = ("F1", "AUC") if data["n_classes"] == 2 else ("Macro-F1", "AUC-OvR")
        lines += [
            "",
            f"## {data['name']} ({data['n_rows']:,} × {data['n_features']}, {data['n_classes']} classes)",
            "",
            f"| Model | Fit (s) | Predict (s) | Accuracy (%) | {f1} | {auc} |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, s in data["summary"].items():
            lines.append(
                f"| {name} | {s['fit_s']:.3f} | {s['predict_s']:.3f} "
                f"| {s['accuracy']:.2f} ± {s['accuracy_std']:.2f} "
                f"| {s['f1']:.4f} ± {s['f1_std']:.4f} | {s['auc']:.4f} ± {s['auc_std']:.4f} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="EvoGBM benchmark on tables of about 500,000 rows")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--rows", type=int, help="rows per dataset, for a quick trial")
    parser.add_argument("--data-dir", type=Path, default=Path(get_data_home()) / "evogbm_large_scale")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent, help="output directory")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")

    warm_up_models()
    payload = {
        "seeds": args.seeds,
        "platform": {"processor": platform.processor(), "logical_cores": os.cpu_count()},
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("lightgbm", "xgboost", "catboost", "numba", "scikit-learn")},
        },
        "datasets": {
            slug: run_dataset(slug, args.data_dir, args.rows, args.seeds) for slug in args.datasets
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "large_scale_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (args.out / "large_scale_results.md").write_text(to_markdown(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
