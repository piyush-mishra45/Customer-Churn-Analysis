"""Export the Power BI data source: cleaned data + out-of-sample model risk scores.

Output: powerbi/data/customer_churn.csv  (UTF-8, comma separated, LF line endings)
Risk columns (ChurnProbability, RiskLevel, PredictedChurn, ScoreSource) come from
outputs/predictions/customer_risk_scores.csv, where every score is out-of-sample.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from src import data_cleaning

logger = logging.getLogger(__name__)
RISK_COLUMNS = ["ChurnProbability", "RiskLevel", "PredictedChurn", "ScoreSource"]


def export(output_path: Path | str | None = None) -> Path:
    """Write the Power BI CSV and return its path."""
    config.ensure_directories()
    out = Path(output_path) if output_path else config.POWERBI_DATA_PATH
    df = data_cleaning.load_clean()
    if config.RISK_SCORES_PATH.exists():
        scores = pd.read_csv(config.RISK_SCORES_PATH, dtype={config.ID_COL: str})
        df = df.merge(scores[[config.ID_COL, *RISK_COLUMNS]], on=config.ID_COL, how="left")
        logger.info("Merged model risk scores for %d customers", int(df["RiskLevel"].notna().sum()))
    else:
        logger.warning("Risk scores not found - exporting without model columns. Run the train step first.")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n", encoding="utf-8")
    logger.info("Power BI data source saved -> %s (%d rows, %d columns)", out, *df.shape)
    return out


if __name__ == "__main__":
    config.setup_logging()
    try:
        export()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
