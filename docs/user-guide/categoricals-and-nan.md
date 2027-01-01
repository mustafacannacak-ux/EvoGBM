# Categoricals & Missing Values

Real-world tabular datasets mix continuous measurements, nominal categories, and missing (`NaN`) entries. EvoGBM handles all three natively inside each training fold with zero manual one-hot encoding or imputation.

## Native Categorical Encoding (`EvoTargetEncoder`)

Pass a `pandas.DataFrame` or NumPy `object` array directly. By default (`cat_features=None`), EvoGBM detects `object`, `category`, and string columns automatically, or you can specify column names/indices explicitly via `cat_features`. Names or positions that do not exist in `X` raise a `ValueError`. Whole-number categories match whether a column is stored as integers or floats (`1` and `1.0` are the same category).

```python
import numpy as np
import pandas as pd
from evogbm import EvoGBMClassifier

df = pd.DataFrame({
    "age": [25.0, 42.0, np.nan, 33.0, 48.0, 55.0],
    "city": ["Istanbul", "Ankara", "Izmir", "Istanbul", "Bursa", "Antalya"],
    "income": [7000.0, 18000.0, 4500.0, 9200.0, np.nan, 24000.0],
})
y = [0, 1, 0, 1, 1, 1]

clf = EvoGBMClassifier(
    n_estimators=20,
    learning_rate=0.10,
    smoothing_bounds=(0.5, 8.0),
    random_state=42,
)
clf.fit(df, y)
probs = clf.predict_proba(df)
```

### How It Works

1. **Ordered Target Statistics:** Training statistics are accumulated sequentially along a random permutation to prevent target leakage into each sample's own encoded value.
2. **Evolved Per-Node Smoothing (\(\alpha_k\)):** Each internal node evolves its own smoothing parameter \(\alpha_k \in [0.5, 8.0]\) (`smoothing_bounds`) via `SmoothingGaussianMutation`:
   \[\tilde{x}_{i,j} = \frac{\text{target\_sum}_{i,j} + \alpha_k \cdot p_{\text{prior}}}{\text{count}_{i,j} + \alpha_k}.\]
3. **Multi-Class One-vs-Rest Channels (\(C \ge 3\)):** Encoding arbitrary integer class indices as a single scalar causes minority-class categories to collide. For multi-class Softmax boosting with categorical columns, `EvoTargetEncoder` builds a 3D `(C, n_samples, n_features)` tensor of class-specific one-vs-rest statistics \(\mathbb{E}[\mathbb{I}(y = c) \mid x_j]\), supplying channel-\(c\) statistics to trees fitted for class \(c\).
4. **Unseen / Out-of-Vocabulary Categories:** Categories absent during training fall back cleanly to the training prior \(p_{\text{prior}}\).

## Native Missing-Value (`NaN`) Routing

Every internal node carries an evolved binary routing bit \(b_{k,\text{nan}} \in \{0, 1\}\). During both Numba training and inference, IEEE-754 `NaN` values bypass hyperplane projection and follow \(b_{k,\text{nan}}\) deterministically left (`0`) or right (`1`). `NaNBitFlipMutation` updates this direction alongside split angles and thresholds.

!!! tip "All-NaN columns and leading NaNs"
    `EvoTargetEncoder` handles leading `NaN` values in object arrays, all-`NaN` numeric columns, and inconsistent DataFrame column orders cleanly, and is verified by the automated test suite.
