# Quickstart

EvoGBM follows the standard **scikit-learn estimator API** (`fit`, `predict`, `predict_proba`, `clone`, `cross_val_score`, `GridSearchCV`).

## Binary Classification

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoGBMClassifier(
    n_estimators=30,
    learning_rate=0.10,
    population_size=60,
    generations=15,
    max_nodes=15,
    oblique=True,
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
print(f"5-Fold Mean AUC-ROC: {scores.mean():.4f} +/- {scores.std():.4f}")
```

## Multi-Class Softmax Classification

`EvoGBMClassifier` automatically selects `SoftmaxCrossEntropyLoss` when `len(np.unique(y)) >= 3`.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from evogbm import EvoGBMClassifier

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

clf = EvoGBMClassifier(
    n_estimators=30,
    learning_rate=0.10,
    oblique=True,
    random_state=42,
)
clf.fit(X_tr, y_tr)

preds = clf.predict(X_te)
acc = accuracy_score(y_te, preds) * 100
f1 = f1_score(y_te, preds, average="macro")
print(f"Accuracy: {acc:.2f}% | Macro-F1: {f1:.4f}")
```

## Continuous Regression & Early Stopping

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error
from evogbm import EvoGBMRegressor

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(
    X[:2500], y[:2500], test_size=0.25, random_state=42
)

reg = EvoGBMRegressor(
    n_estimators=50,
    learning_rate=0.15,
    max_nodes=25,
    oblique=True,
    random_state=42,
)
reg.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=5)

preds = reg.predict(X_val)
r2 = r2_score(y_val, preds)
rmse = root_mean_squared_error(y_val, preds)
print(f"Best iter: {reg.best_iteration_} | R2: {r2:.4f} | RMSE: {rmse:.4f}")
```

## Hyperparameter Tuning with `GridSearchCV`

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

param_grid = {
    "n_estimators": [30, 60],
    "max_nodes": [7, 15, 31],
    "learning_rate": [0.05, 0.15],
}

search = GridSearchCV(
    EvoGBMClassifier(
        population_size=60,
        generations=15,
        oblique=True,
        random_state=42,
    ),
    param_grid=param_grid,
    scoring="roc_auc",
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
)
search.fit(X, y)
print("Best:", search.best_params_, "AUC:", round(search.best_score_, 4))
```
