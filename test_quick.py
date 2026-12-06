import traceback
import sys
import numpy as np

try:
    from models import GenBoostClassifier, GenBoostRegressor

    print("Testing GenBoostClassifier...")
    X = np.random.randn(100, 4).astype(np.float32)
    y_cls = np.random.randint(0, 2, 100)

    clf = GenBoostClassifier(n_estimators=3, population_size=20, generations=5, verbose=True)
    clf.fit(X, y_cls)
    preds = clf.predict(X)
    print("Classification successful! Predictions sample:", preds[:5])

    probs = clf.predict_proba(X)
    print("Probabilities sample:", probs[:2])

    print("\nTesting GenBoostRegressor...")
    y_reg = (X[:, 0] + 2 * X[:, 1]).astype(np.float32)
    reg = GenBoostRegressor(n_estimators=3, population_size=20, generations=5, verbose=False)
    reg.fit(X, y_reg)
    reg_preds = reg.predict(X)
    print("Regression successful! First 5 predictions:", reg_preds[:5])
    print("\nALL TESTS PASSED SUCCESSFULLY!")

except Exception as e:
    traceback.print_exc()
    sys.exit(1)
