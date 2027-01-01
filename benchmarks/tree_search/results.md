# Results: how well must each tree be searched?

## Main questions: test loss with early stopping

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| genetic 12984 vs genetic 816 | 31 of 47 | -2.5% | -4.5% to -0.8% | -0.7% | 0.0210 | 0.1049 |
| memetic 12984 vs memetic 816 | 27 of 47 | -1.1% | -2.4% to +0.1% | -0.2% | 0.2199 | 0.4679 |
| genetic 12984 vs random 12984 | 28 of 47 | -0.9% | -2.7% to +0.7% | -0.5% | 0.3002 | 0.4679 |
| memetic 12984 vs random_cuts 12984 | 26 of 47 | -2.0% | -4.4% to -0.1% | -0.6% | 0.1560 | 0.4679 |
| memetic 816 vs genetic 816 | 25 of 47 | -2.3% | -4.4% to -0.6% | -0.9% | 0.0584 | 0.2337 |

## Descriptive: test loss of the first 30 trees

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| genetic 12984 vs genetic 816 | 40 of 47 | -8.5% | -12.2% to -5.4% | -5.8% | 0.0000 | 0.0000 |
| memetic 12984 vs memetic 816 | 35 of 47 | -4.8% | -7.4% to -2.6% | -2.7% | 0.0000 | 0.0000 |
| genetic 12984 vs random 12984 | 41 of 47 | -10.0% | -13.8% to -6.7% | -8.1% | 0.0000 | 0.0000 |
| memetic 12984 vs random_cuts 12984 | 39 of 47 | -8.0% | -11.7% to -4.9% | -4.1% | 0.0000 | 0.0000 |
| memetic 816 vs genetic 816 | 38 of 47 | -7.4% | -11.1% to -4.5% | -3.7% | 0.0000 | 0.0000 |

## Descriptive: mean change against the released search (genetic, 816)

| Search | Budget | First tree, % of best | Median trees | Training loss | Loss, 30 trees | Loss, early stopping | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| genetic | 56 | 42.9 | 216 | +38.9% | +18.7% | +6.9% | 0.17 |
| genetic | 219 | 56.3 | 172 | +13.9% | +7.8% | +2.4% | 0.40 |
| genetic | 816 | 69.1 | 137 | +0.0% | +0.0% | +0.0% | 0.95 |
| genetic | 3252 | 82.3 | 102 | -18.8% | -4.8% | -0.9% | 3.28 |
| genetic | 12984 | 90.8 | 87 | -34.1% | -8.5% | -2.5% | 11.16 |
| random | 56 | 46.3 | 239 | +46.1% | +17.4% | +5.9% | 0.15 |
| random | 219 | 53.5 | 217 | +22.8% | +10.9% | +1.8% | 0.41 |
| random | 816 | 57.8 | 170 | +11.6% | +7.3% | +0.8% | 1.18 |
| random | 3252 | 61.5 | 159 | +7.3% | +4.0% | -0.3% | 4.19 |
| random | 12984 | 65.4 | 154 | -2.0% | +1.8% | -1.7% | 16.16 |
| memetic | 56 | 64.2 | 134 | -10.5% | +3.4% | +2.1% | 0.59 |
| memetic | 219 | 76.0 | 116 | -21.5% | -2.5% | +0.2% | 1.72 |
| memetic | 816 | 86.3 | 93 | -26.8% | -7.4% | -2.3% | 5.40 |
| memetic | 3252 | 94.6 | 84 | -38.9% | -10.0% | -3.2% | 20.21 |
| memetic | 12984 | 100.0 | 69 | -45.3% | -11.8% | -3.4% | 66.85 |
| random_cuts | 56 | 62.9 | 144 | -15.7% | +4.8% | +2.6% | 0.58 |
| random_cuts | 219 | 69.1 | 123 | -18.0% | +1.2% | +1.0% | 1.89 |
| random_cuts | 816 | 73.2 | 129 | -25.8% | -1.0% | +0.1% | 6.77 |
| random_cuts | 3252 | 76.7 | 121 | -26.9% | -2.5% | -0.4% | 26.86 |
| random_cuts | 12984 | 79.8 | 118 | -30.2% | -4.1% | -1.4% | 109.33 |

## Descriptive: budget steps, genetic, early stopping

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| genetic 219 vs 56 | 41 of 47 | -4.2% | -6.1% to -2.5% | -1.8% | 0.0000 | 0.0000 |
| genetic 816 vs 219 | 33 of 47 | -2.4% | -3.6% to -1.2% | -1.1% | 0.0002 | 0.0005 |
| genetic 3252 vs 816 | 28 of 47 | -0.9% | -2.4% to +0.9% | -0.4% | 0.1047 | 0.2094 |
| genetic 12984 vs 3252 | 26 of 47 | -1.7% | -3.6% to -0.2% | -0.2% | 0.1468 | 0.2094 |

## Descriptive: budget steps, random, early stopping

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random 219 vs 56 | 35 of 47 | -3.8% | -5.4% to -2.4% | -1.8% | 0.0000 | 0.0000 |
| random 816 vs 219 | 27 of 47 | -1.1% | -2.2% to -0.1% | -0.5% | 0.1024 | 0.2049 |
| random 3252 vs 816 | 25 of 47 | -1.1% | -2.0% to -0.2% | -0.1% | 0.1410 | 0.2049 |
| random 12984 vs 3252 | 31 of 47 | -1.3% | -2.3% to -0.5% | -0.4% | 0.0088 | 0.0264 |

## Descriptive: budget steps, memetic, early stopping

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memetic 219 vs 56 | 31 of 47 | -1.9% | -3.5% to -0.1% | -0.9% | 0.0041 | 0.0137 |
| memetic 816 vs 219 | 32 of 47 | -2.5% | -4.2% to -1.0% | -0.7% | 0.0034 | 0.0137 |
| memetic 3252 vs 816 | 28 of 47 | -0.9% | -1.9% to +0.1% | -0.4% | 0.0710 | 0.1419 |
| memetic 12984 vs 3252 | 25 of 47 | -0.2% | -1.0% to +0.6% | -0.1% | 0.7892 | 0.7892 |

## Descriptive: budget steps, random_cuts, early stopping

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random_cuts 219 vs 56 | 29 of 47 | -1.5% | -2.4% to -0.7% | -0.3% | 0.0077 | 0.0308 |
| random_cuts 816 vs 219 | 27 of 47 | -0.9% | -2.0% to +0.2% | -0.2% | 0.0895 | 0.1753 |
| random_cuts 3252 vs 816 | 30 of 47 | -0.6% | -1.2% to +0.1% | -0.3% | 0.0660 | 0.1753 |
| random_cuts 12984 vs 3252 | 28 of 47 | -1.0% | -2.1% to +0.0% | -0.4% | 0.0584 | 0.1753 |

## Three corrections on 49 tables: main questions

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gamma0 vs current | 27 of 49 | -1.8% | -4.6% to +0.2% | -0.0% | 0.3901 | 0.3901 |
| fixed vs current | 36 of 49 | -12.3% | -21.6% to -4.5% | -1.9% | 0.0002 | 0.0006 |
| fast vs current | 36 of 49 | -11.4% | -19.9% to -3.1% | -0.7% | 0.0006 | 0.0012 |
| fixed vs fixed_nogroup | 20 of 26 | -17.2% | -31.5% to -6.0% | -2.8% | 0.0000 | 0.0001 |

## Three corrections: exploratory

| Comparison | First better | Mean change | 95% interval | Median | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fast vs fixed | 26 of 49 | +1.0% | -3.7% to +6.0% | -0.0% | 0.8825 | 1.0000 |
| current vs miter | 14 of 49 | +5.7% | -6.5% to +18.3% | +1.2% | 0.0081 | 0.0565 |
| fixed vs miter | 19 of 49 | -7.3% | -18.4% to +1.6% | +0.4% | 0.8130 | 1.0000 |
| fast vs miter | 20 of 49 | -6.4% | -19.8% to +4.0% | +0.2% | 0.7901 | 1.0000 |
| current vs LightGBM | 25 of 49 | +10.4% | -3.4% to +30.2% | -0.2% | 0.7901 | 1.0000 |
| fixed vs LightGBM | 36 of 49 | -3.2% | -9.0% to +3.0% | -2.0% | 0.0094 | 0.0565 |
| fast vs LightGBM | 35 of 49 | -2.2% | -9.3% to +7.0% | -2.8% | 0.0041 | 0.0326 |
| computed thresholds vs gamma0 | 27 of 49 | -1.2% | -4.3% to +1.9% | -0.3% | 0.4412 | 1.0000 |

Median seconds per fold (both tree sizes): LightGBM 0.10, current 3.15, fast 0.61, fixed 19.32, fixed_nogroup 14.07, gamma0 3.88, miter 0.27

## Quality of single searches (15 development tables, rounds 1, 21, 61)

| Search | Round 1 | Round 21 | Round 61 | Mean | Better than released | Copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10x budget | 91.5 | 78.2 | 59.8 | 76.5 | 45 of 45 |  |
| 10x, mutation 0.20 | 93.4 | 81.0 | 62.5 | 79.0 | 45 of 45 |  |
| mutation 0.20 | 79.2 | 52.9 | 28.6 | 53.6 | 37 of 45 | 7% |
| mutation 0.20, steps x3 | 79.4 | 52.4 | 28.0 | 53.3 | 34 of 45 |  |
| mutation 0.35 | 80.0 | 51.9 | 30.5 | 54.1 | 35 of 45 | 3% |
| pop 120 x 7 gen | 72.0 | 44.1 | 22.1 | 46.1 | 2 of 45 |  |
| pop 30 x 29 gen | 78.3 | 51.1 | 29.5 | 53.0 | 35 of 45 |  |
| random | 67.1 | 36.9 | 15.4 | 39.8 | 1 of 45 |  |
| random 10x | 73.3 | 44.9 | 20.3 | 46.2 | 8 of 45 |  |
| reference | 99.9 | 100.0 | 100.0 | 100.0 | 45 of 45 |  |
| released | 75.7 | 48.7 | 27.2 | 50.5 | 0 of 45 | 21% |
| steps x3 | 77.1 | 49.5 | 27.2 | 51.3 | 29 of 45 |  |
