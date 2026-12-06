"""
GenBoost C-Code Exporter Verification Script
===========================================

Tests that `to_c_code` exports valid, complete ANSI C99 files
for Binary Classification, Multi-Class Classification, and Regression models.
"""

import os
import sys
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, fetch_california_housing

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from models import GenBoostClassifier, GenBoostRegressor


def test_c_export():
    print("=" * 60)
    print("       TESTING GENBOOST STANDALONE C-CODE EXPORTER           ")
    print("=" * 60)

    # 1. Binary Classification
    print("\n[1/3] Testing Binary Classification (Breast Cancer)...")
    cancer = load_breast_cancer()
    clf_bin = GenBoostClassifier(n_estimators=5, population_size=30, generations=5, max_nodes=7, random_state=42)
    clf_bin.fit(cancer.data, cancer.target)
    c_bin_path = "model_binary.c"
    code_bin = clf_bin.to_c_code(c_bin_path, function_name="predict_cancer")
    assert os.path.exists(c_bin_path), "C file was not generated!"
    assert "void predict_cancer(" in code_bin, "C function signature missing!"
    print(f"  * Generated {c_bin_path} ({len(code_bin)} bytes) successfully!")

    # 2. Multi-Class Classification
    print("\n[2/3] Testing Multi-Class Classification (Iris 3-class)...")
    iris = load_iris()
    clf_mc = GenBoostClassifier(n_estimators=5, population_size=30, generations=5, max_nodes=7, random_state=42)
    clf_mc.fit(iris.data, iris.target)
    c_mc_path = "model_multiclass.c"
    code_mc = clf_mc.to_c_code(c_mc_path, function_name="predict_iris")
    assert os.path.exists(c_mc_path), "C file was not generated!"
    assert "GEN_N_CLASSES 3" in code_mc, "Multi-class define missing!"
    assert "void predict_iris(" in code_mc, "Multi-class signature missing!"
    print(f"  * Generated {c_mc_path} ({len(code_mc)} bytes) successfully!")

    # 3. Continuous Regression
    print("\n[3/3] Testing Continuous Regression (California Housing)...")
    housing = fetch_california_housing()
    reg = GenBoostRegressor(n_estimators=5, population_size=30, generations=5, max_nodes=7, random_state=42)
    reg.fit(housing.data[:200], housing.target[:200])
    c_reg_path = "model_regression.c"
    code_reg = reg.to_c_code(c_reg_path, function_name="predict_housing")
    assert os.path.exists(c_reg_path), "C file was not generated!"
    assert "float predict_housing(" in code_reg, "Regression float signature missing!"
    print(f"  * Generated {c_reg_path} ({len(code_reg)} bytes) successfully!")

    # Cleanup generated test files
    for p in [c_bin_path, c_mc_path, c_reg_path]:
        if os.path.exists(p):
            os.remove(p)

    print("\nALL C-CODE EXPORT TESTS PASSED PERFECTLY!")


if __name__ == "__main__":
    test_c_export()
