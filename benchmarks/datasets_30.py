"""
Unified 30-Dataset Benchmark Loader for GenBoost
================================================

Single source of truth for all 30 datasets evaluated in GenBoost:
- 15 Binary Classification datasets (mixed+NaN, purely/heavily categorical,
  imbalanced, skewed, high-dimensional, correlated continuous, nonlinear)
- 1 Synthetic Geometric Ablation dataset (Rotated Diagonal)
- 7 Multi-Class Classification datasets (3 to 10 classes, continuous,
  geometric ratios, purely categorical, mixed)
- 7 Continuous Regression datasets (nonlinear, correlated, mixed+NaN, skewed)

Preserves raw pandas DataFrames with exact feature names and genuine NaN entries
so descriptive statistics and fold-local encoders reflect original data cleanly.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass
class DatasetBundle:
    slug: str
    name: str
    short_name: str
    task: str  # "binary", "ablation", "multiclass", "regression"
    X_df: pd.DataFrame
    y: np.ndarray
    cat_cols: List[int]
    source_key: str
    source_label: str
    target_desc: str
    notes: str = ""


def _standardize_df_types(df: pd.DataFrame) -> tuple[pd.DataFrame, List[int]]:
    """Preserves NaNs cleanly while separating numeric vs. categorical columns."""
    out = df.copy()
    cat_cols: List[int] = []
    for idx, col in enumerate(out.columns):
        dt = out[col].dtype
        if isinstance(dt, pd.CategoricalDtype) or pd.api.types.is_object_dtype(dt) or pd.api.types.is_string_dtype(dt):
            # Convert categorical entries to object while keeping real NaNs as np.nan
            s = out[col].astype("object")
            out[col] = s.where(pd.notna(s), np.nan)
            cat_cols.append(idx)
        elif pd.api.types.is_bool_dtype(dt):
            out[col] = out[col].astype(np.float32)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    return out, cat_cols


# ---------------------------------------------------------------------------
# 1. BINARY CLASSIFICATION (15 DATASETS)
# ---------------------------------------------------------------------------

def _load_titanic() -> DatasetBundle:
    raw = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df = raw.frame.drop(["name", "ticket", "cabin", "boat", "body", "home.dest"], axis=1)
    df = df.dropna(subset=["survived"]).reset_index(drop=True)
    y = df["survived"].astype(int).to_numpy()
    X_raw = df.drop("survived", axis=1)
    X_df, cat_cols = _standardize_df_types(X_raw)
    return DatasetBundle(
        slug="titanic", name="Titanic Survival", short_name="Titanic Survival",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="dawson1995unusual,vanschoren2014openml",
        source_label="Dawson (1995) / OpenML",
        target_desc="Binary survival indicator (0 = perished, 1 = survived)",
    )


def _load_german_credit() -> DatasetBundle:
    raw = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df = raw.frame.reset_index(drop=True)
    y = (df["class"].astype(str) == "good").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(df.drop("class", axis=1))
    return DatasetBundle(
        slug="german_credit", name="German Credit Risk", short_name="German Credit Risk",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="hofmann1994statlog",
        source_label="Hofmann (1994) / UCI",
        target_desc="Creditworthiness classification (0 = bad, 1 = good)",
    )


def _load_wdbc() -> DatasetBundle:
    c = load_breast_cancer(as_frame=True)
    X_df, cat_cols = _standardize_df_types(c.data)
    y = c.target.to_numpy().astype(int)
    return DatasetBundle(
        slug="wdbc", name="Breast Cancer (WDBC)", short_name="Breast Cancer (WDBC)",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="street1993nuclear",
        source_label="Street et al. (1993) / UCI",
        target_desc="Breast mass diagnosis (0 = malignant, 1 = benign)",
    )


def _load_banknote() -> DatasetBundle:
    raw = fetch_openml("banknote-authentication", version=1, as_frame=True, parser="auto")
    df = raw.frame.reset_index(drop=True)
    y = (df["Class"].astype(str) == "2").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(df.drop("Class", axis=1))
    return DatasetBundle(
        slug="banknote", name="Banknote Authentication", short_name="Banknote Auth.",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="lohweg2012banknote,vanschoren2014openml",
        source_label="Lohweg (2012) / OpenML",
        target_desc="Banknote authenticity (0 = genuine, 1 = forged)",
    )


def _load_ionosphere() -> DatasetBundle:
    raw = fetch_openml("ionosphere", version=1, as_frame=True, parser="auto")
    df = raw.frame.reset_index(drop=True)
    y = (df["class"].astype(str) == "g").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(df.drop("class", axis=1))
    return DatasetBundle(
        slug="ionosphere", name="Ionosphere Radar", short_name="Ionosphere Radar",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="sigillito1989classification",
        source_label="Sigillito et al. (1989) / UCI",
        target_desc="Radar return structure (0 = bad, 1 = good)",
    )


def _load_pima() -> DatasetBundle:
    raw = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = raw.frame.reset_index(drop=True)
    y = (df["class"].astype(str) == "tested_positive").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(df.drop("class", axis=1))
    return DatasetBundle(
        slug="pima", name="Pima Indians Diabetes", short_name="Pima Diabetes",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="smith1988using,vanschoren2014openml",
        source_label="Smith et al. (1988) / OpenML",
        target_desc="Diabetes onset within 5 years (0 = negative, 1 = positive)",
    )


def _load_synthetic_xor() -> DatasetBundle:
    rng = np.random.default_rng(42)
    X = rng.uniform(-2.5, 2.5, size=(1200, 2)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    flip = rng.random(1200) < 0.08
    y[flip] = 1 - y[flip]
    X_df = pd.DataFrame(X, columns=["x1", "x2"])
    return DatasetBundle(
        slug="synthetic_xor", name="Synthetic Non-Linear XOR", short_name="Synthetic XOR",
        task="binary", X_df=X_df, y=y, cat_cols=[],
        source_key="Synthetic",
        source_label="Synthetic",
        target_desc="Quadrant XOR indicator (x1 * x2 > 0) with 8% label noise",
    )


def _load_credit_approval() -> DatasetBundle:
    raw = fetch_openml(data_id=29, as_frame=True, parser="auto")
    y = (raw.target.astype(str) == "+").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="credit_approval", name="Credit Approval (CRX)", short_name="Credit Approval",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="quinlan1987simplifying",
        source_label="Quinlan (1987) / UCI",
        target_desc="Credit card application approval (0 = rejected, 1 = approved)",
    )


def _load_adult() -> DatasetBundle:
    raw = fetch_openml(data_id=1590, as_frame=True, parser="auto")
    y_full = (raw.target.astype(str).str.contains(">50K")).astype(int).to_numpy()
    X_full = raw.data.reset_index(drop=True)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=3000, random_state=42)
    idx, _ = next(sss.split(X_full, y_full))
    X_df, cat_cols = _standardize_df_types(X_full.iloc[idx].reset_index(drop=True))
    y = y_full[idx]
    return DatasetBundle(
        slug="adult", name="Adult Census Income", short_name="Adult Census",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="kohavi1996scaling",
        source_label="Kohavi (1996) / UCI",
        target_desc="Annual income > USD 50K indicator (stratified subsample n=3,000, seed=42)",
        notes="Stratified subsample of 3,000 rows from 48,842 rows.",
    )


def _load_heart_statlog() -> DatasetBundle:
    raw = fetch_openml(data_id=53, as_frame=True, parser="auto")
    y = (raw.target.astype(str) == "present").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="heart_statlog", name="Heart Disease (Statlog)", short_name="Heart Statlog",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="detrano1989international",
        source_label="Detrano et al. (1989) / UCI",
        target_desc="Presence of heart disease (0 = absent, 1 = present)",
    )


def _load_sonar() -> DatasetBundle:
    raw = fetch_openml(data_id=40, as_frame=True, parser="auto")
    y = (raw.target.astype(str) == "Mine").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="sonar", name="Sonar (Mines vs. Rocks)", short_name="Sonar",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="gorman1988analysis",
        source_label="Gorman & Sejnowski (1988) / UCI",
        target_desc="Sonar reflection object (0 = rock cylinder, 1 = metal mine)",
    )


def _load_spambase() -> DatasetBundle:
    raw = fetch_openml(data_id=44, as_frame=True, parser="auto")
    y = (raw.target.astype(str) == "1").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="spambase", name="Spambase Email Classification", short_name="Spambase",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="hopkins1999spambase",
        source_label="Hopkins et al. (1999) / UCI",
        target_desc="Unsolicited commercial e-mail flag (0 = non-spam, 1 = spam)",
    )


def _load_qsar_biodeg() -> DatasetBundle:
    raw = fetch_openml(data_id=1494, as_frame=True, parser="auto")
    y = (raw.target.astype(str) == "2").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="qsar_biodeg", name="QSAR Biodegradation", short_name="QSAR Biodeg.",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="mansouri2013quantitative",
        source_label="Mansouri et al. (2013) / UCI",
        target_desc="Chemical biodegradability (0 = non-ready, 1 = ready biodegradable)",
    )


def _load_blood_transfusion() -> DatasetBundle:
    raw = fetch_openml(data_id=1464, as_frame=True, parser="auto")
    y = (raw.target.astype(str) == "2").astype(int).to_numpy()
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="blood_transfusion", name="Blood Transfusion Service", short_name="Blood Transfusion",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="yeh2009knowledge",
        source_label="Yeh et al. (2009) / UCI",
        target_desc="Blood donation in March 2007 (0 = no, 1 = yes)",
    )


def _load_bank_marketing() -> DatasetBundle:
    raw = fetch_openml(data_id=1461, as_frame=True, parser="auto")
    y_full = (raw.target.astype(str) == "2").astype(int).to_numpy()
    X_full = raw.data.reset_index(drop=True)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=3000, random_state=42)
    idx, _ = next(sss.split(X_full, y_full))
    X_df, cat_cols = _standardize_df_types(X_full.iloc[idx].reset_index(drop=True))
    y = y_full[idx]
    return DatasetBundle(
        slug="bank_marketing", name="Bank Marketing (Direct)", short_name="Bank Marketing",
        task="binary", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="moro2014data",
        source_label="Moro et al. (2014) / UCI",
        target_desc="Term deposit subscription (stratified subsample n=3,000, ~11.7% positive)",
        notes="Stratified subsample of 3,000 rows from 45,211 rows.",
    )


# ---------------------------------------------------------------------------
# 2. GEOMETRIC ABLATION (1 DATASET)
# ---------------------------------------------------------------------------

def _load_rotated_diagonal() -> DatasetBundle:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(1500, 2)).astype(np.float32)
    y = ((X[:, 0] + 1.5 * X[:, 1]) > 0).astype(int)
    flip = rng.random(1500) < 0.04
    y[flip] = 1 - y[flip]
    X_df = pd.DataFrame(X, columns=["x1", "x2"])
    return DatasetBundle(
        slug="rotated_diagonal", name="Rotated Diagonal (x1 + 1.5x2 > 0)", short_name="Rotated Diagonal",
        task="ablation", X_df=X_df, y=y, cat_cols=[],
        source_key="Synthetic",
        source_label="Synthetic",
        target_desc="Tilted linear boundary (x1 + 1.5*x2 > 0) with 4% label noise",
    )


# ---------------------------------------------------------------------------
# 3. MULTI-CLASS CLASSIFICATION (7 DATASETS)
# ---------------------------------------------------------------------------

def _load_iris() -> DatasetBundle:
    d = load_iris(as_frame=True)
    X_df, cat_cols = _standardize_df_types(d.data)
    return DatasetBundle(
        slug="iris", name="Iris", short_name="Iris",
        task="multiclass", X_df=X_df, y=d.target.to_numpy().astype(int), cat_cols=cat_cols,
        source_key="fisher1936use",
        source_label="Fisher (1936) / UCI",
        target_desc="3 Iris botanical species (Setosa, Versicolor, Virginica)",
    )


def _load_wine() -> DatasetBundle:
    d = load_wine(as_frame=True)
    X_df, cat_cols = _standardize_df_types(d.data)
    return DatasetBundle(
        slug="wine", name="Wine Recognition", short_name="Wine Recognition",
        task="multiclass", X_df=X_df, y=d.target.to_numpy().astype(int), cat_cols=cat_cols,
        source_key="aeberhard1992wine",
        source_label="Aeberhard et al. (1992) / UCI",
        target_desc="3 Italian wine cultivar classes",
    )


def _load_digits() -> DatasetBundle:
    d = load_digits(as_frame=True)
    X_df, cat_cols = _standardize_df_types(d.data)
    return DatasetBundle(
        slug="digits", name="Optical Handwritten Digits", short_name="Optical Digits",
        task="multiclass", X_df=X_df, y=d.target.to_numpy().astype(int), cat_cols=cat_cols,
        source_key="alpaydin1998optdigits",
        source_label="Alpaydin & Kaynak (1998) / UCI",
        target_desc="10 handwritten digit classes (0..9) from 8x8 pixel intensities",
    )


def _load_glass() -> DatasetBundle:
    raw = fetch_openml(data_id=41, as_frame=True, parser="auto")
    y_str = raw.target.astype(str)
    classes = sorted(y_str.unique())
    cmap = {c: i for i, c in enumerate(classes)}
    y = y_str.map(cmap).to_numpy().astype(int)
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="glass", name="Glass Identification", short_name="Glass ID",
        task="multiclass", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="evett1987rule",
        source_label="Evett & Spiehler (1987) / UCI",
        target_desc=f"{len(classes)} forensic glass types from oxide composition",
    )


def _load_vehicle() -> DatasetBundle:
    raw = fetch_openml(data_id=54, as_frame=True, parser="auto")
    y_str = raw.target.astype(str)
    classes = sorted(y_str.unique())
    y = y_str.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(int)
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="vehicle", name="Vehicle Silhouettes", short_name="Vehicle Sil.",
        task="multiclass", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="siebert1987vehicle",
        source_label="Siebert (1987) / Statlog",
        target_desc="4 vehicle classes (bus, opel, saab, van) from 18 geometric moments",
    )


def _load_car_eval() -> DatasetBundle:
    raw = fetch_openml(data_id=40975, as_frame=True, parser="auto")
    y_str = raw.target.astype(str)
    classes = sorted(y_str.unique())
    y = y_str.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(int)
    # All 6 attributes are purely categorical
    X_raw = raw.data.reset_index(drop=True).astype("object")
    X_df, cat_cols = _standardize_df_types(X_raw)
    return DatasetBundle(
        slug="car_eval", name="Car Evaluation", short_name="Car Evaluation",
        task="multiclass", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="bohanec1988knowledge",
        source_label="Bohanec & Rajkovic (1988) / UCI",
        target_desc="4 acceptability classes (unacc, acc, good, vgood); 100% categorical",
    )


def _load_cmc() -> DatasetBundle:
    raw = fetch_openml(data_id=23, as_frame=True, parser="auto")
    y_str = raw.target.astype(str)
    classes = sorted(y_str.unique())
    y = y_str.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(int)
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    return DatasetBundle(
        slug="cmc", name="Contraceptive Method Choice", short_name="Contraceptive (CMC)",
        task="multiclass", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="lim2000comparison",
        source_label="Lim et al. (2000) / UCI",
        target_desc="3 contraceptive method choices (none, long-term, short-term)",
    )


# ---------------------------------------------------------------------------
# 4. CONTINUOUS REGRESSION (7 DATASETS)
# ---------------------------------------------------------------------------

def _load_california_housing() -> DatasetBundle:
    d = fetch_california_housing(as_frame=True)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(d.data), size=2500, replace=False)
    X_df, cat_cols = _standardize_df_types(d.data.iloc[idx].reset_index(drop=True))
    y = d.target.to_numpy()[idx].astype(np.float32)
    return DatasetBundle(
        slug="california_housing", name="California Housing", short_name="California Housing",
        task="regression", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="pace1997sparse",
        source_label="Pace & Barry (1997)",
        target_desc="Median district house value (100k USD); random subsample n=2,500",
        notes="Random subsample of 2,500 rows (seed=42) from 20,640 districts.",
    )


def _load_diabetes_reg() -> DatasetBundle:
    d = load_diabetes(as_frame=True)
    X_df, cat_cols = _standardize_df_types(d.data)
    y = d.target.to_numpy().astype(np.float32)
    return DatasetBundle(
        slug="diabetes_reg", name="Diabetes Disease Progression", short_name="Diabetes Prog.",
        task="regression", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="efron2004least",
        source_label="Efron et al. (2004)",
        target_desc="Quantitative diabetes progression measure after one year",
    )


def _load_concrete() -> DatasetBundle:
    raw = fetch_openml(data_id=44959, as_frame=True, parser="auto")
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    y = pd.to_numeric(raw.target, errors="coerce").to_numpy().astype(np.float32)
    return DatasetBundle(
        slug="concrete", name="Concrete Compressive Strength", short_name="Concrete Strength",
        task="regression", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="yeh1998modeling",
        source_label="Yeh (1998) / UCI",
        target_desc="Concrete compressive strength (MPa)",
    )


def _load_energy_heat() -> DatasetBundle:
    raw = fetch_openml(data_id=44960, as_frame=True, parser="auto")
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    y = pd.to_numeric(raw.target, errors="coerce").to_numpy().astype(np.float32)
    return DatasetBundle(
        slug="energy_heat", name="Energy Efficiency (Heating Load)", short_name="Energy Efficiency",
        task="regression", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="tsanas2012accurate",
        source_label="Tsanas & Xifara (2012) / UCI",
        target_desc="Residential building heating load (kWh/m^2)",
    )


def _load_abalone() -> DatasetBundle:
    raw = fetch_openml(data_id=42726, as_frame=True, parser="auto")
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    y = pd.to_numeric(raw.target, errors="coerce").to_numpy().astype(np.float32)
    return DatasetBundle(
        slug="abalone", name="Abalone Age Prediction", short_name="Abalone Age",
        task="regression", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="nash1994population",
        source_label="Nash et al. (1994) / UCI",
        target_desc="Number of shell rings (age proxy = rings + 1.5 years)",
    )


def _load_auto_mpg() -> DatasetBundle:
    raw = fetch_openml(data_id=196, as_frame=True, parser="auto")
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    y = pd.to_numeric(raw.target, errors="coerce").to_numpy().astype(np.float32)
    return DatasetBundle(
        slug="auto_mpg", name="Auto MPG Fuel Consumption", short_name="Auto MPG",
        task="regression", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="quinlan1993combining",
        source_label="Quinlan (1993) / UCI",
        target_desc="City-cycle fuel consumption (miles per gallon)",
    )


def _load_airfoil() -> DatasetBundle:
    raw = fetch_openml(data_id=44957, as_frame=True, parser="auto")
    X_df, cat_cols = _standardize_df_types(raw.data.reset_index(drop=True))
    y = pd.to_numeric(raw.target, errors="coerce").to_numpy().astype(np.float32)
    return DatasetBundle(
        slug="airfoil", name="Airfoil Self-Noise", short_name="Airfoil Noise",
        task="regression", X_df=X_df, y=y, cat_cols=cat_cols,
        source_key="brooks1989airfoil",
        source_label="Brooks et al. (1989) / NASA-UCI",
        target_desc="Scaled sound pressure level (dB)",
    )


DATASET_LOADERS: List[Callable[[], DatasetBundle]] = [
    # 15 Binary
    _load_titanic,
    _load_german_credit,
    _load_wdbc,
    _load_banknote,
    _load_ionosphere,
    _load_pima,
    _load_synthetic_xor,
    _load_credit_approval,
    _load_adult,
    _load_heart_statlog,
    _load_sonar,
    _load_spambase,
    _load_qsar_biodeg,
    _load_blood_transfusion,
    _load_bank_marketing,
    # 1 Oblique Ablation
    _load_rotated_diagonal,
    # 7 Multi-Class
    _load_iris,
    _load_wine,
    _load_digits,
    _load_glass,
    _load_vehicle,
    _load_car_eval,
    _load_cmc,
    # 7 Regression
    _load_california_housing,
    _load_diabetes_reg,
    _load_concrete,
    _load_energy_heat,
    _load_abalone,
    _load_auto_mpg,
    _load_airfoil,
]


def load_all_datasets(tasks: Optional[List[str]] = None) -> List[DatasetBundle]:
    """Loads all 30 datasets (or a filtered list of tasks) in deterministic order."""
    bundles = [fn() for fn in DATASET_LOADERS]
    if tasks is not None:
        task_set = set(tasks)
        bundles = [b for b in bundles if b.task in task_set]
    return bundles


def prepare_baseline_matrices(X_tr_df: pd.DataFrame, X_te_df: pd.DataFrame, cat_cols: List[int]) -> tuple[np.ndarray, np.ndarray]:
    """Fold-local OrdinalEncoder encoding for baseline GBDT / CART models (preserves NaNs)."""
    from sklearn.preprocessing import OrdinalEncoder

    n_cols = X_tr_df.shape[1]
    out_tr = np.empty(X_tr_df.shape, dtype=np.float32)
    out_te = np.empty(X_te_df.shape, dtype=np.float32)

    if cat_cols:
        oe = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )
        tr_cat_in = X_tr_df.iloc[:, cat_cols].astype("object").where(pd.notna(X_tr_df.iloc[:, cat_cols]), np.nan)
        te_cat_in = X_te_df.iloc[:, cat_cols].astype("object").where(pd.notna(X_te_df.iloc[:, cat_cols]), np.nan)
        tr_cat = oe.fit_transform(tr_cat_in)
        te_cat = oe.transform(te_cat_in)
        for k, c in enumerate(cat_cols):
            out_tr[:, c] = tr_cat[:, k].astype(np.float32)
            out_te[:, c] = te_cat[:, k].astype(np.float32)

    cat_set = set(cat_cols)
    for c in range(n_cols):
        if c not in cat_set:
            out_tr[:, c] = pd.to_numeric(X_tr_df.iloc[:, c], errors="coerce").to_numpy(dtype=np.float32)
            out_te[:, c] = pd.to_numeric(X_te_df.iloc[:, c], errors="coerce").to_numpy(dtype=np.float32)

    return out_tr, out_te
