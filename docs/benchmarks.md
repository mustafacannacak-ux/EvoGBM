# Benchmarks

EvoGBM is compared with LightGBM, XGBoost, CatBoost and a single CART tree on
30 public and synthetic tables with up to 4,600 rows, and on three tables with
about 500,000 rows. Everything runs on the CPU (AMD Ryzen 7 9700X).

**In short:** on small tables with 30 trees, EvoGBM performs on a par with the
established boosting libraries. After tuning with early stopping it has a slightly
lower test loss than LightGBM and XGBoost on most datasets, but not than CatBoost
or miter, a library with random oblique splits. None of these differences is
significant when all four libraries are corrected for together. It trains much more slowly than LightGBM and XGBoost, and it is
weak on purely categorical tables. On large tables LightGBM and XGBoost
are more accurate and train much faster.

## Small tables

All models use the same 5-fold splits, 30 trees and the same learning rate. The
baselines grow trees of depth 4. EvoGBM is limited to depth 3 for classification
and 4 for regression. Bold marks the best value of a row, and ranks run from 1
(best) to 5.

<figure class="fig-card" markdown="span">
  ![Mean ranks of five models on three groups of datasets](assets/mean-ranks-light.svg#only-light)
  ![Mean ranks of five models on three groups of datasets](assets/mean-ranks-dark.svg#only-dark)
  <figcaption>Models inside the shaded band do not differ significantly from EvoGBM (Nemenyi critical difference, &alpha; = 0.05).</figcaption>
</figure>

### Binary classification, 15 datasets

| | EvoGBM | LightGBM | XGBoost | CatBoost | CART |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Accuracy (%) | 86.26 | **86.45** | 86.22 | 86.08 | 82.53 |
| Mean rank | 2.37 | **2.13** | 2.80 | 2.83 | 4.87 |
| AUC | **0.9032** | 0.9020 | 0.8983 | 0.9009 | 0.8270 |
| Mean rank | **2.20** | **2.20** | 3.07 | 2.53 | 5.00 |

### Multi-class classification, 7 datasets

| | EvoGBM | LightGBM | XGBoost | CatBoost | CART |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Accuracy (%) | **84.17** | 83.96 | 83.10 | 81.43 | 74.96 |
| Mean rank | **1.79** | 2.36 | 2.64 | 3.21 | 5.00 |
| Macro-F1 | 0.7997 | **0.8109** | 0.7837 | 0.7443 | 0.6902 |
| Mean rank | **1.43** | 2.14 | 3.00 | 3.71 | 4.71 |

### Regression, 7 datasets

| | EvoGBM | LightGBM | XGBoost | CatBoost | CART |
| :--- | ---: | ---: | ---: | ---: | ---: |
| R² | **0.7637** | 0.7601 | 0.7557 | 0.7395 | 0.6279 |
| Mean rank | **1.86** | 2.43 | 2.43 | 3.29 | 5.00 |
| RMSE | **10.1520** | 10.1805 | 10.3902 | 10.2052 | 12.3335 |
| Mean rank | **1.86** | 2.43 | 2.43 | 3.29 | 5.00 |

### With a small tuning grid

Nested cross-validation on the 15 binary datasets, with 12 candidate settings per
model:

| | EvoGBM | LightGBM | XGBoost | CatBoost | CART |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Accuracy (%) | 86.70 | 86.68 | 86.35 | **86.87** | 83.01 |
| Mean rank | 2.33 | 2.53 | 3.17 | **2.23** | 4.73 |
| AUC | 0.9065 | 0.9025 | 0.9008 | **0.9085** | 0.8461 |
| Mean rank | 2.27 | 2.83 | 2.97 | **1.93** | 5.00 |

### What the tests say

- EvoGBM beats the single CART tree by more than the Nemenyi critical difference
  in all three groups. Wilcoxon tests with Holm correction confirm this on the 15
  binary datasets (p = 0.0002). With only 7 datasets, the smallest p-value this
  test can give is 0.0625.
- The differences between EvoGBM, LightGBM, XGBoost and CatBoost are not
  significant in the tables above, with or without tuning.

Per-dataset scores are in
[`results_30datasets.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/results_30datasets.md)
and
[`nested_hpo_results.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/nested_hpo_results.md).

## Tuned with early stopping

The grid above is small and covers only binary datasets. This comparison uses all
29 datasets, 20 settings per model and fold (the default and 19 random draws), and
up to 1,000 trees with early stopping. Settings are chosen by 3-fold
cross-validation inside each training fold. The protocol was written down before
the run: the main question is the test loss (log-loss or RMSE), and only a
Holm-corrected p below 0.05 counts as a difference.

[miter](https://github.com/misterekkk/miter) 0.1.0 also splits on random combinations of
two or three features. It was added later, on the same folds and with its own protocol
fixed in advance. The last column therefore gives p-values corrected over all four libraries.

| Library | EvoGBM has lower loss | Median change | Mean change | 95% interval of the mean | Holm p, first three | Holm p, all four |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 19 of 29 | -1.9% | +1.5% | -11.9% to +25.2% | 0.0415 | 0.0553 |
| XGBoost | 22 of 29 | -1.8% | -2.1% | -13.8% to +14.2% | 0.0415 | 0.0553 |
| CatBoost | 13 of 29 | +0.3% | +2.8% | -8.0% to +20.2% | 0.8647 | 0.8647 |
| miter | 8 of 29 | +0.9% | +10.4% | -1.6% to +35.1% | | 0.1246 |

Negative changes mean that EvoGBM has the lower loss. Mean ranks of the five
models over all 29 datasets, and their tuning times:

| | EvoGBM | LightGBM | XGBoost | CatBoost | miter |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Test loss | 2.86 | 3.66 | 3.76 | 2.72 | **2.00** |
| AUC, accuracy or R² | 3.17 | 3.55 | 3.55 | 2.81 | **1.91** |
| Median tuning time per fold (s, one thread) | 72 | **3** | 5 | 121 | 8 |

In the original comparison with three libraries, EvoGBM has a lower test loss than
LightGBM and XGBoost by the rule above and does not differ significantly from CatBoost. With miter in
the same family of tests, the p-values for LightGBM and XGBoost rise just above 0.05.
The difference from miter is not significant either (0.0623 before correction), but
its direction favors miter. The advantage over LightGBM and XGBoost therefore cannot
be credited to the genetic search. The results have clear limits:

- **The gain is small.** The median change is about 2%, and AUC, accuracy and R²
  show no significant difference from LightGBM, XGBoost and CatBoost in any task group.
- **One dataset goes badly wrong.** On Car Evaluation, where all features are
  categorical, EvoGBM has a log-loss of 0.123 against 0.008 to 0.024 for the other
  libraries, and 95.4% accuracy against more than 99.5%. This is the main reason
  why the mean changes are worse than the medians.
- **It may depend on the features.** On the 20 datasets without categorical
  features, EvoGBM has a lower loss than LightGBM on 16 and XGBoost on 17. On the
  nine others it does so on three and five. This split was not planned in advance.
- **It is not an independent confirmation.** There is one set of outer folds, and the
  datasets are the same as above.

Losses, scores, tree counts and times per dataset are in
[`tuned_comparison.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/tuned_comparison.md)
and, with miter, in
[`oblique_comparison.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/oblique_comparison.md).

## Large tables

Three tables with 464,809 or 400,000 training rows: mean scores and median times
over five random 80/20 splits. AUC is one-vs-rest for more than two classes.

| Dataset | | LightGBM | XGBoost | CatBoost | EvoGBM, 5% of rows | EvoGBM, all rows |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Covertype, 7 classes | Accuracy (%) | **75.16** | 73.94 | 69.97 | 70.61 | 70.84 |
|  | AUC | **0.9520** | 0.9494 | 0.9285 | 0.9339 | 0.9336 |
|  | Training (s) | **0.79** | 1.59 | 1.47 | 5.93 | 31.81 |
| HIGGS, 2 classes | Accuracy (%) | **70.42** | 70.40 | 69.05 | 68.32 | 68.22 |
|  | AUC | **0.7785** | **0.7785** | 0.7636 | 0.7545 | 0.7545 |
|  | Training (s) | 0.34 | **0.28** | 0.53 | 0.60 | 3.42 |
| MSLR-WEB10K, 5 classes | Accuracy (%) | **56.20** | 55.89 | 55.28 | 55.09 | 55.07 |
|  | AUC | **0.7478** | 0.7424 | 0.7163 | 0.7036 | 0.7091 |
|  | Training (s) | **2.44** | 2.75 | 3.37 | 4.80 | 21.43 |

LightGBM and XGBoost lead in accuracy, AUC and training time on all three
tables. Against CatBoost, EvoGBM is more accurate on Covertype and less accurate
on HIGGS and MSLR-WEB10K. F1 scores, prediction times and the GOSS variant are in
[`large_scale_results.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/large_scale_results.md).

## What do two-feature splits and the genetic search add?

This experiment switches the two design choices on and off separately, on 29
datasets with five repetitions of 5-fold cross-validation. Random search draws all
its trees from the distribution of the starting population and keeps the best one.
Both searches evaluate 816 trees per fitted tree. Negative changes mean that the first
variant has the lower test loss.

| First against second variant | Lower loss | Median change | Mean change | 95% interval of the mean | Holm p |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **30 trees** | | | | | |
| Two features against one, genetic search | 26 of 29 | -2.6% | -5.1% | -9.3% to -2.3% | < 0.0001 |
| Genetic against random search, two features | 26 of 29 | -5.9% | -9.0% | -13.2% to -5.5% | < 0.0001 |
| **Up to 300 trees, early stopping** | | | | | |
| Two features against one, genetic search | 24 of 29 | -1.3% | -6.1% | -12.0% to -2.1% | 0.0022 |
| Genetic against random search, two features | 14 of 29 | +0.2% | -0.3% | -1.6% to +0.9% | 1.0000 |

- **Two-feature splits help in both settings**, and random search gives the same
  picture. The typical gain is modest. The means are larger partly because of
  Banknote Authentication, where all losses are close to zero.
- **The genetic search helps when the number of trees is small.** It fits the training
  data better on all 29 datasets, but with early stopping we found no difference in
  test loss. Population size and number of generations stayed at their defaults; the
  next section varies them.

The full reports, including random search with one feature, are
[`search_ablation_results.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/search_ablation_results.md)
and
[`search_ablation_early_stopping.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/search_ablation_early_stopping.md).

### A closer look at three datasets

The same search with and without two-feature splits, 5-fold accuracy in percent
with 30 trees:

| Dataset | One feature per split | Two-feature splits | Difference |
| :--- | ---: | ---: | ---: |
| Rotated Diagonal (synthetic) | 93.07 | 95.53 | +2.47 |
| Breast Cancer | 95.96 | 96.14 | +0.18 |
| Titanic | 79.99 | 80.29 | +0.31 |

The gain is clear on the synthetic table, whose class boundary is a tilted line,
and smaller than the fold-to-fold variation on the two real ones. The mean gain is
0.98 points (one-sided Wilcoxon p = 0.022 over 15 folds that are not independent). In a
[second run](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/oblique_benchmark_results.md)
with another sample of the synthetic table it is 0.69 points and not significant
(p = 0.058).

<figure class="fig-card" markdown="span">
  ![Decision boundaries of four models on a tilted line and on XOR](assets/decision-boundaries-light.svg#only-light)
  ![Decision boundaries of four models on a tilted line and on XOR](assets/decision-boundaries-dark.svg#only-dark)
  <figcaption>Decision boundaries and test accuracy on two synthetic tables with 150 held-out points. On such a small test set, one point is 0.7 percentage points.</figcaption>
</figure>

## How well must each tree be searched?

This experiment varies the number of evaluated trees per fitted tree on 47 OpenML tables
with binary or numeric targets and at most 2,000 rows. None of them is among the datasets
above. Models use up to 1,000 trees with early stopping. Changes are means relative to the
default genetic search, and negative values mean a lower loss.

| Search | Evaluated trees | First tree, gain in % of the best found | Median number of trees | Test loss, at most 30 trees | Test loss, early stopping |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Genetic | 56 | 43 | 216 | +18.7% | +6.9% |
| **Genetic (default)** | 816 | 69 | 137 | 0 | 0 |
| Genetic | 12,984 | 91 | 87 | -8.5% | -2.5% |
| Random | 816 | 58 | 170 | +7.3% | +0.8% |
| Random | 12,984 | 65 | 154 | +1.8% | -1.7% |

- **The genetic search finds better trees.** On average, random search with 16 times the budget
  does not reach the first tree of the default genetic search.
- **Boosting hides most of this.** With early stopping, weaker searches catch up by adding
  trees. Going from 816 to 12,984 evaluated trees lowers the test loss on 31 of 47 tables,
  but the difference is not significant (Holm p = 0.10). Neither is the difference between
  genetic and random search at the largest budget (28 of 47, p = 0.47).
- **Small effects remain possible.** The rules for these tests were fixed in advance, and no
  interval was narrow enough to call two searches equal.
- **In practice,** a larger `population_size` and `generations` are mainly worth trying when the
  number of trees must stay small. The largest budget trains about 12 times longer.

The report also covers searches with computed thresholds and an experiment on category groups:
[`tree_search/results.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/tree_search/results.md).

## Training and prediction time

Median training time per fold in seconds, after a warm-up run:

| | EvoGBM | LightGBM | XGBoost | CatBoost | CART |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Binary | 0.038 | 0.006 | 0.007 | 0.039 | 0.002 |
| Multi-class | 0.165 | 0.011 | 0.019 | 0.042 | 0.001 |
| Regression | 0.061 | 0.006 | 0.008 | 0.037 | 0.001 |
| Tuning with 12 candidates, binary | 2.24 | 0.34 | 0.61 | 2.08 | 0.19 |

Prediction is fast on small batches. A model with 25 trees needs about
0.35 µs per row at 300 rows, against 0.71 µs for XGBoost. At 100,000 rows
XGBoost is faster (0.031 against 0.044 µs). These times vary by a factor of up to two
between runs.

## Reproduce the results

```bash
git clone https://github.com/mustafacannacak-ux/EvoGBM.git
cd EvoGBM
pip install -r benchmarks/requirements.txt   # the versions behind these results
pip install --no-deps -e .

python benchmarks/run_30dataset_benchmarks.py
python benchmarks/run_nested_hpo_benchmark.py
python benchmarks/run_oblique_benchmark.py
python benchmarks/run_search_ablation.py
python benchmarks/run_search_ablation.py --early-stopping
python benchmarks/run_tuned_comparison.py --out tuned_run   # about 1.5 hours with 14 jobs
pip install miter==0.1.0
python benchmarks/run_oblique_comparison.py --out tuned_run
python benchmarks/run_large_scale_benchmark.py   # downloads about 373 MB
```

`run_tuned_comparison.py` and `run_oblique_comparison.py` skip folds that are already in their
output folder. The
published folds are in `benchmarks/`, so pass a new folder with `--out` to compute
them again.

The commands for the search experiments are in
[`tree_search/README.md`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/tree_search/README.md).

The results come from Python 3.14.6 on Windows 11. Repeated runs on that machine
give identical scores. Other library versions, operating systems or processors
may change the last digits, and times depend on the machine. Dataset descriptions, feature statistics and SHAP plots are in
[`paper/supplementary/`](https://github.com/mustafacannacak-ux/EvoGBM/tree/main/paper/supplementary).
