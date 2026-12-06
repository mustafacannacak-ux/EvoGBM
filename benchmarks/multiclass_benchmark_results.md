# GenBoost 5-Fold CV Multi-Class Benchmark Results

| Dataset | Classes | Model | Accuracy (%) | F1-Macro | Time (s) |
| --- | --- | --- | --- | --- | --- |
| Iris (3 Classes) | 3 | Baseline CART | 94.67 ± 2.67% | 0.9464 ± 0.0268 | 0.001 |
| Iris (3 Classes) | 3 | XGBoost | 96.00 ± 3.89% | 0.9590 ± 0.0404 | 0.026 |
| Iris (3 Classes) | 3 | LightGBM | 96.00 ± 2.49% | 0.9598 ± 0.0251 | 0.256 |
| Iris (3 Classes) | 3 | CatBoost | 96.00 ± 3.89% | 0.9598 ± 0.0390 | 0.059 |
| Iris (3 Classes) | 3 | GenBoost (Ours) | 96.00 ± 3.89% | 0.9598 ± 0.0390 | 0.109 |
| Wine Recognition (3 Classes) | 3 | Baseline CART | 89.32 ± 3.80% | 0.8960 ± 0.0361 | 0.001 |
| Wine Recognition (3 Classes) | 3 | XGBoost | 94.92 ± 3.35% | 0.9507 ± 0.0296 | 0.010 |
| Wine Recognition (3 Classes) | 3 | LightGBM | 96.05 ± 3.89% | 0.9594 ± 0.0401 | 0.007 |
| Wine Recognition (3 Classes) | 3 | CatBoost | 97.19 ± 2.52% | 0.9721 ± 0.0249 | 0.034 |
| Wine Recognition (3 Classes) | 3 | GenBoost (Ours) | 97.17 ± 3.13% | 0.9731 ± 0.0285 | 0.121 |
| Optical Digits (10 Classes) | 10 | Baseline CART | 67.05 ± 3.00% | 0.6606 ± 0.0361 | 0.008 |
| Optical Digits (10 Classes) | 10 | XGBoost | 94.10 ± 0.54% | 0.9412 ± 0.0057 | 0.076 |
| Optical Digits (10 Classes) | 10 | LightGBM | 95.77 ± 0.60% | 0.9577 ± 0.0059 | 0.038 |
| Optical Digits (10 Classes) | 10 | CatBoost | 93.49 ± 0.98% | 0.9349 ± 0.0098 | 0.068 |
| Optical Digits (10 Classes) | 10 | GenBoost (Ours) | 94.71 ± 0.61% | 0.9472 ± 0.0061 | 1.020 |

## Aggregate Mean Accuracy

- Baseline CART: 83.68%
- XGBoost: 95.01%
- LightGBM: 95.94%
- CatBoost: 95.56%
- GenBoost (Ours): 95.96%
