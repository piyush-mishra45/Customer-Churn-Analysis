"""Data validation and cleaning pipeline for the IBM Telco churn dataset.

Steps (see ``run``):
  1. Load the raw CSV and validate it automatically (schema, allowed values).
  2. Strip whitespace, convert ``TotalCharges`` to numeric, handle missing values.
  3. Remove duplicate records.
  4. Validate data types and check logical consistency between columns.
  5. Report outliers (IQR rule) - values are plausible, so they are flagged, not removed.
  6. Add derived reporting columns (ChurnFlag, TenureGroup, ...).
  7. Encode categorical variables into a separate, fully numeric file.
  8. Save everything to ``data/processed/``.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/data_cleaning.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


class DatasetValidationError(Exception):
    """Raised when the raw dataset is missing or does not match the expected schema."""


# --------------------------------------------------------------------------
# Loading & validation
# --------------------------------------------------------------------------
def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw Telco CSV, with a helpful error if it has not been downloaded."""
    path = Path(path) if path else config.RAW_DATA_PATH
    if not path.exists():
        raise DatasetValidationError(
            f"Dataset not found at '{path}'.\n"
            f"Download '{config.RAW_FILENAME}' from "
            "https://www.kaggle.com/datasets/blastchar/telco-customer-churn "
            f"and place it in '{config.RAW_DIR}'. See data/README.md."
        )
    try:
        df = pd.read_csv(path, dtype={"customerID": str})
    except Exception as exc:  # pragma: no cover - defensive
        raise DatasetValidationError(f"Could not read '{path}': {exc}") from exc
    logger.info("Loaded raw dataset: %d rows x %d columns from %s", *df.shape, path)
    return df


def validate_raw(df: pd.DataFrame) -> dict:
    """Automatically validate the raw dataset.

    Fatal problems (missing columns, empty file, unexpected category values in the
    target) raise ``DatasetValidationError``. Softer problems are returned as warnings.
    """
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [c for c in config.RAW_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in config.RAW_COLUMNS]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
    if extra_cols:
        warnings.append(f"Unexpected extra columns (ignored): {extra_cols}")
    if len(df) == 0:
        errors.append("Dataset has no rows.")
    if errors:
        raise DatasetValidationError("; ".join(errors))

    if df[config.ID_COL].duplicated().any():
        warnings.append(f"{int(df[config.ID_COL].duplicated().sum())} duplicated customerID values")

    for col, allowed in config.ALLOWED_VALUES.items():
        series = df[col]
        if col != "SeniorCitizen":
            series = series.astype("string").str.strip()
        bad = set(series.dropna().unique()) - allowed
        if bad:
            msg = f"Column '{col}' has unexpected values: {sorted(map(str, bad))[:5]}"
            if col == config.TARGET:
                errors.append(msg)
            else:
                warnings.append(msg)
    if errors:
        raise DatasetValidationError("; ".join(errors))

    for col in ("tenure", "MonthlyCharges"):
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.isna().any():
            warnings.append(f"Column '{col}' contains non-numeric values")
        if (numeric < 0).any():
            warnings.append(f"Column '{col}' contains negative values")

    report = {"rows": int(len(df)), "columns": int(df.shape[1]),
              "errors": errors, "warnings": warnings, "passed": not errors}
    for w in warnings:
        logger.warning("Validation warning: %s", w)
    logger.info("Raw dataset validation passed (%d warnings)", len(warnings))
    return report


# --------------------------------------------------------------------------
# Cleaning helpers
# --------------------------------------------------------------------------
def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Trim leading/trailing whitespace from every text column."""
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip().astype(object)
    return df


def convert_total_charges(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Convert TotalCharges to numeric and impute the few blanks.

    In this dataset the blanks all belong to customers with ``tenure == 0`` (they have
    signed up but have not yet been billed), so the correct value is 0.0 rather than a
    statistical guess. Any other blank falls back to ``tenure * MonthlyCharges``.
    """
    df = df.copy()
    before = df["TotalCharges"].copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank = int(df["TotalCharges"].isna().sum())
    tenure_zero = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[tenure_zero, "TotalCharges"] = 0.0
    still_missing = df["TotalCharges"].isna()
    df.loc[still_missing, "TotalCharges"] = (df.loc[still_missing, "tenure"]
                                             * df.loc[still_missing, "MonthlyCharges"])
    info = {
        "non_numeric_or_blank_before": n_blank,
        "imputed_as_zero_new_customers": int(tenure_zero.sum()),
        "imputed_as_tenure_x_monthly": int(still_missing.sum()),
        "example_raw_values": [repr(v) for v in before[before.astype(str).str.strip() == ""].head(3)],
    }
    logger.info("TotalCharges: %d blank -> %d set to 0 (tenure=0), %d estimated",
                n_blank, info["imputed_as_zero_new_customers"], info["imputed_as_tenure_x_monthly"])
    return df, info


def check_consistency(df: pd.DataFrame) -> dict:
    """Count logically inconsistent records (nothing is silently altered)."""
    issues = {
        "phone_service_no_but_multiplelines_not_nophone": int(
            ((df["PhoneService"] == "No") & (df["MultipleLines"] != "No phone service")).sum()),
        "no_internet_but_addon_not_nointernet": int(
            ((df["InternetService"] == "No")
             & (df[config.ADDON_SERVICES] != "No internet service").any(axis=1)).sum()),
        "internet_but_addon_says_no_internet": int(
            ((df["InternetService"] != "No")
             & (df[config.ADDON_SERVICES] == "No internet service").any(axis=1)).sum()),
        "tenure_zero_but_positive_total_charges": int(
            ((df["tenure"] == 0) & (df["TotalCharges"] > 0)).sum()),
        "tenure_positive_but_zero_total_charges": int(
            ((df["tenure"] > 0) & (df["TotalCharges"] <= 0)).sum()),
        "total_charges_below_monthly_charges_with_tenure_over_1": int(
            ((df["tenure"] > 1) & (df["TotalCharges"] < df["MonthlyCharges"])).sum()),
        "senior_citizen_not_binary": int((~df["SeniorCitizen"].isin([0, 1])).sum()),
        "tenure_outside_0_72": int((~df["tenure"].between(0, 72)).sum()),
        "non_positive_monthly_charges": int((df["MonthlyCharges"] <= 0).sum()),
    }
    # Informational: how far does TotalCharges drift from tenure x MonthlyCharges?
    expected = df["tenure"] * df["MonthlyCharges"]
    mask = expected > 0
    drift = ((df.loc[mask, "TotalCharges"] - expected[mask]).abs() / expected[mask])
    issues["info_total_vs_tenure_x_monthly_gt_25pct_drift"] = int((drift > 0.25).sum())
    total_flags = sum(v for k, v in issues.items() if not k.startswith("info_"))
    logger.info("Consistency check: %d hard inconsistencies found", total_flags)
    return issues


def detect_outliers(df: pd.DataFrame) -> dict:
    """IQR (1.5 x IQR) outlier counts for numeric columns. Reported, not removed."""
    result = {}
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((df[col] < lo) | (df[col] > hi)).sum())
        result[col] = {"lower_fence": round(float(lo), 2), "upper_fence": round(float(hi), 2),
                       "n_outliers": n, "min": round(float(df[col].min()), 2),
                       "max": round(float(df[col].max()), 2)}
    logger.info("Outlier scan (IQR): %s", {k: v["n_outliers"] for k, v in result.items()})
    return result


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add reporting columns used by SQL, Power BI and Streamlit (not by the model)."""
    df = df.copy()
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(df["tenure"], bins=config.TENURE_BINS,
                               labels=config.TENURE_LABELS).astype(object)
    df["MonthlyChargesBand"] = pd.cut(df["MonthlyCharges"], bins=config.CHARGE_BINS,
                                      labels=config.CHARGE_LABELS, right=False).astype(object)
    df["SeniorCitizenLabel"] = np.where(df["SeniorCitizen"] == 1, "Senior", "Non-Senior")
    segment = np.select(
        [
            (df["Contract"] == "Month-to-month") & (df["tenure"] <= 12),
            (df["Contract"] == "Month-to-month"),
            (df["Contract"] != "Month-to-month") & (df["MonthlyCharges"] >= 70),
        ],
        config.CUSTOMER_SEGMENTS[:3],
        default=config.CUSTOMER_SEGMENTS[3],
    )
    df["CustomerSegment"] = segment
    return df


def encode_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return a fully numeric version of the cleaned data.

    Binary columns -> 0/1, multi-class columns -> one-hot. This file is provided for
    reference / correlation analysis. The ML pipeline performs its own encoding inside a
    scikit-learn Pipeline so encoders are fitted on training data only (no leakage).
    """
    out = pd.DataFrame({config.ID_COL: df[config.ID_COL]})
    out["gender_Male"] = (df["gender"] == "Male").astype(int)
    out["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    for col in ("Partner", "Dependents", "PhoneService", "PaperlessBilling"):
        out[col] = (df[col] == "Yes").astype(int)
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        out[col] = df[col]
    multi = ["MultipleLines", "InternetService", *config.ADDON_SERVICES, "Contract", "PaymentMethod"]
    dummies = pd.get_dummies(df[multi], prefix=multi, prefix_sep="_", dtype=int)
    out = pd.concat([out, dummies], axis=1)
    out[config.TARGET_FLAG] = df[config.TARGET_FLAG].astype(int)
    return out


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean a validated raw dataframe and return ``(clean_df, report)``."""
    report: dict = {"rows_raw": int(len(df)), "columns_raw": int(df.shape[1])}
    report["missing_values_before"] = {c: int(v) for c, v in df.isna().sum().items() if v}

    df = _strip_strings(df[config.RAW_COLUMNS])
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise").astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise").astype(float)

    df, tc_info = convert_total_charges(df)
    report["total_charges"] = tc_info

    n_full_dups = int(df.duplicated().sum())
    n_id_dups = int(df.duplicated(subset=[config.ID_COL]).sum())
    df = df.drop_duplicates().drop_duplicates(subset=[config.ID_COL], keep="first")
    report["duplicates_removed"] = {"full_row": n_full_dups, "duplicate_customer_id": n_id_dups}
    logger.info("Duplicates removed: %d full rows, %d duplicate IDs", n_full_dups, n_id_dups)

    report["missing_values_after"] = {c: int(v) for c, v in df.isna().sum().items() if v}
    if df.isna().any().any():  # pragma: no cover - defensive
        raise DatasetValidationError(f"Unhandled missing values remain: {report['missing_values_after']}")

    report["consistency_checks"] = check_consistency(df)
    report["outliers_iqr"] = detect_outliers(df)

    df = add_derived_columns(df).reset_index(drop=True)
    report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    report["rows_clean"] = int(len(df))
    report["columns_clean"] = int(df.shape[1])
    report["churn_counts"] = {k: int(v) for k, v in df["Churn"].value_counts().items()}
    return df, report


def prepare_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Light-weight, row-wise cleaning for NEW data that is about to be scored.

    Accepts raw Telco-format data (``TotalCharges`` as text, possibly blank) with or
    without the ``customerID`` / ``Churn`` columns, and returns the model input columns.
    """
    missing = [c for c in config.MODEL_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")
    out = _strip_strings(df[config.MODEL_INPUT_COLUMNS])
    for col in ("SeniorCitizen", "tenure"):
        out[col] = pd.to_numeric(out[col], errors="raise").astype(int)
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="raise").astype(float)
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    blank = out["TotalCharges"].isna()
    out.loc[blank, "TotalCharges"] = out.loc[blank, "tenure"] * out.loc[blank, "MonthlyCharges"]
    return out


def run(raw_path: Path | str | None = None, output_dir: Path | str | None = None) -> dict:
    """Execute the full cleaning pipeline and write results to ``data/processed``."""
    config.ensure_directories()
    out_dir = Path(output_dir) if output_dir else config.PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(raw_path)
    validation = validate_raw(raw)
    clean_df, report = clean(raw)
    report["validation"] = validation
    report["shape_raw"] = list(raw.shape)
    report["shape_clean"] = list(clean_df.shape)

    clean_path = out_dir / config.CLEAN_DATA_PATH.name
    encoded_path = out_dir / config.ENCODED_DATA_PATH.name
    report_path = out_dir / config.QUALITY_REPORT_PATH.name
    clean_df.to_csv(clean_path, index=False, lineterminator="\n", encoding="utf-8")
    encode_dataset(clean_df).to_csv(encoded_path, index=False, lineterminator="\n", encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved cleaned data -> %s", clean_path)
    logger.info("Saved encoded data -> %s", encoded_path)
    logger.info("Saved data-quality report -> %s", report_path)
    return report


def load_clean(path: Path | str | None = None) -> pd.DataFrame:
    """Load the cleaned dataset produced by ``run`` (raises a clear error if absent)."""
    path = Path(path) if path else config.CLEAN_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned data not found at '{path}'. Run `python main.py --step clean` first.")
    return pd.read_csv(path, dtype={config.ID_COL: str})


if __name__ == "__main__":
    config.setup_logging()
    try:
        run()
    except DatasetValidationError as exc:
        logger.error("%s", exc)
        sys.exit(1)
