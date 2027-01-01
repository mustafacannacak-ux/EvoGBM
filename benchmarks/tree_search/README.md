# How well must each tree be searched?

Three experiments about the genetic search of EvoGBM. They support Sections 4.9 and 4.10 of the
paper. The library itself is used as released; all variants live in these scripts.

| Script | Question | Stored results |
| --- | --- | --- |
| `search_budget.py` | Does a better search for each tree improve the final model? 47 tables, four searches, 56 to 12,984 evaluated trees per fitted tree | `search_budget_folds.jsonl` |
| `corrected_splits.py` | Do computed thresholds, category groups, and no leaf penalty help? 49 tables | `corrected_splits_folds.jsonl` |
| `search_quality.py` | How good is a single search, and how often does it copy trees? 15 development tables | `search_quality.json` |

`analyse.py` turns the stored results into [`results.md`](results.md). The rules of the first two
experiments are in the script headers and were fixed before the first run. Since then the scripts
were only renamed, reformatted, and given portable paths. Rerunning 124 of their jobs gave exactly
the stored numbers.

## Run it again

```bash
pip install miter==0.1.0 lightgbm pyarrow                       # miter and lightgbm: corrected_splits.py only
python benchmarks/tree_search/download_tables.py                # about 67 MB from OpenML
python benchmarks/tree_search/search_budget.py rows.jsonl       # about 80 minutes with 14 processes
python benchmarks/tree_search/corrected_splits.py rows2.jsonl
python benchmarks/tree_search/search_quality.py                 # overwrites search_quality.json
python benchmarks/tree_search/analyse.py
```

`select_tables.py` shows how the 49 tables were chosen from OpenML metadata. The tables are not
part of this repository. One of them, *socmob*, may only be used for non-commercial scholarly and
teaching purposes.
