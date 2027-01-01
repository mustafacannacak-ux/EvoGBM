"""Evaluate the three experiments of this folder from the stored fold results.

The decision rules are in the headers of search_budget.py and corrected_splits.py.
Everything marked descriptive was not part of them.

    python benchmarks/tree_search/analyse.py            # writes results.md
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).parent
SEARCHES = ("genetic", "random", "memetic", "random_cuts")
BUDGETS = (56, 219, 816, 3252, 12984)
QUESTIONS = [
    (("genetic", 12984), ("genetic", 816)),
    (("memetic", 12984), ("memetic", 816)),
    (("genetic", 12984), ("random", 12984)),
    (("memetic", 12984), ("random_cuts", 12984)),
    (("memetic", 816), ("genetic", 816)),
]


def percent(log_ratio):
    return 100 * np.expm1(log_ratio)


def compare(a, b):
    """Log ratio per dataset; negative changes mean that `a` has the lower value."""
    ratio = np.log(a / b).dropna().to_numpy()
    draws = np.random.default_rng(0).choice(ratio, (20000, len(ratio)))
    low, high = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return {
        "better": int((ratio < 0).sum()),
        "n": len(ratio),
        "mean": percent(ratio.mean()),
        "low": percent(low),
        "high": percent(high),
        "median": percent(np.median(ratio)),
        "p": wilcoxon(ratio).pvalue,
    }


def holm(p_values):
    p = np.asarray(p_values)
    order = np.argsort(p)
    stepwise = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.empty(len(p))
    adjusted[order] = np.maximum.accumulate(stepwise).clip(max=1)
    return adjusted


def rows_of(comparisons):
    """Markdown rows of (label, result) pairs with Holm correction over all of them."""
    adjusted = holm([r["p"] for _, r in comparisons])
    head = "| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |\n"
    head += "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    return head + "\n".join(
        f"| {label} | {r['better']} of {r['n']} | {r['mean']:+.1f}% "
        f"| {r['low']:+.1f}% to {r['high']:+.1f}% | {r['median']:+.1f}% | {r['p']:.4f} | {q:.4f} |"
        for (label, r), q in zip(comparisons, adjusted)
    )


def budget_means():
    """Mean over the folds: measure -> dataset x (search, budget)."""
    d = pd.read_json(HERE / "search_budget_folds.jsonl", lines=True)
    assert len(d) == 4700 and not d.duplicated(["dataset", "fold", "search", "budget"]).any()
    keys = ["dataset", "search", "budget"]
    measures = ("loss", "loss30", "train", "first", "trees", "sec")
    return {m: d.groupby(keys)[m].mean().unstack([1, 2]) for m in measures}


def split_means():
    d = pd.read_json(HERE / "corrected_splits_folds.jsonl", lines=True)
    assert not d.duplicated(["id", "seed", "fold", "variant"]).any()
    table = d.pivot_table(index="dataset", columns="variant", values="loss")
    seconds = d.pivot_table(index="dataset", columns="variant", values="sec")
    return table, seconds, d.drop_duplicates("dataset").set_index("dataset")


def quality_shares():
    """Mean fitness per state in percent of the best tree that any search found there."""
    d = pd.DataFrame(json.loads((HERE / "search_quality.json").read_text()))
    state = ["dataset", "round"]
    d["share"] = 100 * d.fit / d.groupby(state).fit.transform("max")
    return d, d.pivot_table(index=state, columns="search", values="share")


def main():
    out = ["# Results: how well must each tree be searched?\n"]
    m = budget_means()
    name = "{0[0]} {0[1]}".format
    for key, title in (
        ("loss", "Main questions: test loss with early stopping"),
        ("loss30", "Descriptive: test loss of the first 30 trees"),
    ):
        found = [(f"{name(a)} vs {name(b)}", compare(m[key][a], m[key][b])) for a, b in QUESTIONS]
        out += [f"## {title}\n", rows_of(found) + "\n"]
    out += ["## Descriptive: mean change against the released search (genetic, 816)\n"]
    best = m["first"].max(axis=1)
    out += [
        "| Search | Budget | First tree, % of best | Median trees | Training loss "
        "| Loss, 30 trees | Loss, early stopping | Seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in SEARCHES:
        for b in BUDGETS:
            change = [
                percent(np.log(m[k][s, b] / m[k]["genetic", 816]).mean())
                for k in ("train", "loss30", "loss")
            ]
            out.append(
                f"| {s} | {b} | {100 * (m['first'][s, b] / best).mean():.1f} "
                f"| {m['trees'][s, b].median():.0f} | "
                + " | ".join(f"{c:+.1f}%" for c in change)
                + f" | {m['sec'][s, b].mean():.2f} |"
            )
    for s in SEARCHES:
        steps = [
            (f"{s} {b} vs {a}", compare(m["loss"][s, b], m["loss"][s, a]))
            for a, b in zip(BUDGETS, BUDGETS[1:])
        ]
        out += [f"\n## Descriptive: budget steps, {s}, early stopping\n", rows_of(steps)]
    loss, seconds, info = split_means()
    with_categories = info.index[info.cats > 0]
    main_four = [
        ("gamma0 vs current", compare(loss.gamma0, loss.current)),
        ("fixed vs current", compare(loss.fixed, loss.current)),
        ("fast vs current", compare(loss.fast, loss.current)),
        (
            "fixed vs fixed_nogroup",
            compare(*(loss.loc[with_categories, v] for v in ("fixed", "fixed_nogroup"))),
        ),
    ]
    out += ["\n## Three corrections on 49 tables: main questions\n", rows_of(main_four)]
    extra = [
        ("fast", "fixed"),
        ("current", "miter"),
        ("fixed", "miter"),
        ("fast", "miter"),
        ("current", "LightGBM"),
        ("fixed", "LightGBM"),
        ("fast", "LightGBM"),
    ]
    exploratory = [(f"{a} vs {b}", compare(loss[a], loss[b])) for a, b in extra]
    # Without category groups, the variant differs from gamma0 in the thresholds only
    cuts = loss.fixed_nogroup.fillna(loss.fixed)
    exploratory.append(("computed thresholds vs gamma0", compare(cuts, loss.gamma0)))
    out += [
        "\n## Three corrections: exploratory\n",
        rows_of(exploratory),
        "\nMedian seconds per fold (both tree sizes): "
        + ", ".join(f"{k} {v:.2f}" for k, v in seconds.median().items()),
    ]
    d, share = quality_shares()
    out += [
        "\n## Quality of single searches (15 development tables, rounds 1, 21, 61)\n",
        "| Search | Round 1 | Round 21 | Round 61 | Mean | Better than released | Copies |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in share:
        by_round = share[s].groupby("round").mean()
        copies = d[d.search == s].clones.mean()
        out.append(
            f"| {s} | "
            + " | ".join(f"{v:.1f}" for v in by_round)
            + f" | {by_round.mean():.1f} | {(share[s] > share.released).sum()} of {len(share)}"
            + f" | {'' if np.isnan(copies) else f'{100 * copies:.0f}%'} |"
        )
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
