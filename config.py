"""Central configuration for the Customer Churn Analysis project.

Every path, column list and modelling constant lives here so that the rest of
the code base never hard-codes file locations or magic numbers.
"""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the project root, so the project is relocatable)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
SQL_RESULTS_DIR = OUTPUTS_DIR / "sql_results"
REPORTS_DIR = PROJECT_ROOT / "reports"
SQL_DIR = PROJECT_ROOT / "sql"
POWERBI_DIR = PROJECT_ROOT / "powerbi"
POWERBI_DATA_DIR = POWERBI_DIR / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RAW_DATA_PATH = RAW_DIR / RAW_FILENAME
CLEAN_DATA_PATH = PROCESSED_DIR / "telco_churn_clean.csv"
ENCODED_DATA_PATH = PROCESSED_DIR / "telco_churn_encoded.csv"
QUALITY_REPORT_PATH = PROCESSED_DIR / "data_quality_report.json"

MODEL_PATH = MODELS_DIR / "churn_model.joblib"
CANDIDATES_PATH = MODELS_DIR / "candidate_models.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
CV_RESULTS_PATH = OUTPUTS_DIR / "cv_results.csv"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
MODEL_EVALUATION_PATH = OUTPUTS_DIR / "model_evaluation.json"
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"
RISK_SCORES_PATH = PREDICTIONS_DIR / "customer_risk_scores.csv"

POWERBI_DATA_PATH = POWERBI_DATA_DIR / "customer_churn.csv"
SQLITE_DB_PATH = PROCESSED_DIR / "customer_churn_db.sqlite"
SCHEMA_MYSQL_PATH = SQL_DIR / "schema.sql"
SCHEMA_SQLITE_PATH = SQL_DIR / "schema_sqlite.sql"
ANALYSIS_SQL_PATH = SQL_DIR / "churn_analysis.sql"

REPORT_PDF_PATH = REPORTS_DIR / "Customer_Churn_Analysis_Report.pdf"
BUSINESS_INSIGHTS_PATH = REPORTS_DIR / "business_insights.md"

# --------------------------------------------------------------------------
# Dataset schema
# --------------------------------------------------------------------------
ID_COL = "customerID"
TARGET = "Churn"
TARGET_FLAG = "ChurnFlag"

# Columns present in the raw IBM Telco file, in file order.
RAW_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]

# Columns the model consumes (everything except ID and target).
MODEL_INPUT_COLUMNS = [c for c in RAW_COLUMNS if c not in (ID_COL, TARGET)]

# Columns added during cleaning for reporting / BI (never used as model inputs).
DERIVED_COLUMNS = [
    "ChurnFlag", "TenureGroup", "MonthlyChargesBand",
    "SeniorCitizenLabel", "CustomerSegment",
]

NUMERIC_RAW = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
ADDON_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
PROTECTION_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]

# Allowed values used by the automatic dataset validation.
ALLOWED_VALUES = {
    "gender": {"Female", "Male"},
    "SeniorCitizen": {0, 1},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    },
    "Churn": {"Yes", "No"},
}

# Binning used for TenureGroup / MonthlyChargesBand (labels sort alphabetically).
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]
CHARGE_BINS = [0, 35, 70, 90, float("inf")]
CHARGE_LABELS = ["1. Low (<$35)", "2. Medium ($35-70)", "3. High ($70-90)", "4. Very high ($90+)"]

CUSTOMER_SEGMENTS = [
    "1. New month-to-month (<=12m)",
    "2. Established month-to-month",
    "3. Contract - high spend (>=$70)",
    "4. Contract - standard spend",
]

# --------------------------------------------------------------------------
# Machine-learning settings
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
THRESHOLD_BETA = 1.0          # F-beta used to choose the decision threshold (1.0 = F1)
THRESHOLD_GRID_STEP = 0.01
MODEL_SELECTION_METRIC = "roc_auc"   # cross-validated metric used to pick the winner

# --------------------------------------------------------------------------
# Database (SQLite is the zero-setup default; MySQL is configured by env vars)
# --------------------------------------------------------------------------
DB_NAME = "customer_churn_db"
TABLE_NAME = "customer_churn"
MYSQL_SETTINGS = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
}

# --------------------------------------------------------------------------
# Visual identity (shared by charts, PDF report and Streamlit app)
# --------------------------------------------------------------------------
COLOR_NAVY = "#0B1F3A"
COLOR_BLUE = "#1E6FD9"
COLOR_CYAN = "#00B8D9"
COLOR_CHURN = "#F2545B"
COLOR_RETAINED = "#1E6FD9"
COLOR_GREY = "#8A94A6"
COLOR_LIGHT = "#EAF2FB"


def ensure_directories() -> None:
    """Create every output directory the pipeline writes to."""
    for directory in (
        RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, MODELS_DIR, FIGURES_DIR,
        PREDICTIONS_DIR, SQL_RESULTS_DIR, REPORTS_DIR, POWERBI_DATA_DIR, LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure console + rotating-file logging (idempotent, ASCII-safe)."""
    root = logging.getLogger()
    if getattr(root, "_churn_configured", False):
        return
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file_handler = RotatingFileHandler(LOGS_DIR / "churn_project.log", maxBytes=1_000_000,
                                       backupCount=3, encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)
    root._churn_configured = True  # type: ignore[attr-defined]
