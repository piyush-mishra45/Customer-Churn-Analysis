"""Feature engineering, train/test splitting and the sklearn preprocessing pipeline.

Leakage control
---------------
* ``add_features`` is purely row-wise (no statistics are learned from the data), so it is
  safe to apply anywhere.
* Scaling and one-hot encoding are performed by a ``ColumnTransformer`` that lives *inside*
  the scikit-learn ``Pipeline``. It is therefore fitted on training folds only - never on
  the test set, and never on the validation fold during cross-validation.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config

ENGINEERED_NUMERIC = [
    "NumAddOnServices", "NumProtectionServices", "HasInternet", "AutoPay",
    "AvgMonthlySpend", "ChargeVsHistory", "IsNewCustomer", "HasPartnerOrDependents",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with engineered features appended (row-wise only)."""
    out = df.copy()
    addons = out[config.ADDON_SERVICES] == "Yes"
    protect = out[config.PROTECTION_SERVICES] == "Yes"
    out["NumAddOnServices"] = addons.sum(axis=1).astype(int)
    out["NumProtectionServices"] = protect.sum(axis=1).astype(int)
    out["HasInternet"] = (out["InternetService"] != "No").astype(int)
    out["AutoPay"] = out["PaymentMethod"].astype(str).str.contains("automatic", case=False).astype(int)
    tenure = out["tenure"].astype(float)
    # For brand-new customers (tenure 0) fall back to the current monthly price.
    out["AvgMonthlySpend"] = np.where(tenure > 0, out["TotalCharges"] / tenure.where(tenure > 0, 1.0),
                                      out["MonthlyCharges"])
    # Positive = customer now pays more per month than their historical average.
    out["ChargeVsHistory"] = out["MonthlyCharges"] - out["AvgMonthlySpend"]
    out["IsNewCustomer"] = (out["tenure"] <= 12).astype(int)
    out["HasPartnerOrDependents"] = ((out["Partner"] == "Yes") | (out["Dependents"] == "Yes")).astype(int)
    return out


def build_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the cleaned dataframe into raw model inputs ``X`` and binary target ``y``."""
    X = df[config.MODEL_INPUT_COLUMNS].copy()
    y = df[config.TARGET_FLAG].astype(int)
    X.index = df[config.ID_COL].values
    y.index = X.index
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float | None = None,
               random_state: int | None = None):
    """Stratified train/test split. Deterministic, so evaluation can reproduce it."""
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE if test_size is None else test_size,
        random_state=config.RANDOM_STATE if random_state is None else random_state,
        stratify=y,
    )


def build_preprocessor(X_sample: pd.DataFrame) -> Pipeline:
    """Create (unfitted) feature-engineering + imputation/scaling/encoding steps.

    ``X_sample`` is only used to discover column *names and types*; no statistics are
    taken from it, so passing training data here does not leak anything.
    """
    engineered = add_features(X_sample.head(5))
    numeric_cols = [c for c in engineered.columns if pd.api.types.is_numeric_dtype(engineered[c])]
    categorical_cols = [c for c in engineered.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    column_transformer = ColumnTransformer(
        [("num", numeric_pipe, numeric_cols), ("cat", categorical_pipe, categorical_cols)],
        remainder="drop", verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("encode", column_transformer),
    ])


def get_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Names of the encoded features after fitting (for coefficient inspection)."""
    return list(fitted_pipeline.named_steps["preprocess"].named_steps["encode"].get_feature_names_out())


def risk_level(probability: float | np.ndarray | pd.Series, threshold: float) -> np.ndarray:
    """Map churn probabilities to Low / Medium / High risk tiers.

    High   : probability >= decision threshold (the customer is predicted to churn)
    Medium : probability >= half the decision threshold
    Low    : everything else
    The decision threshold is learned from cross-validated training predictions.
    """
    p = np.asarray(probability, dtype=float)
    return np.where(p >= threshold, "High", np.where(p >= threshold / 2.0, "Medium", "Low"))
