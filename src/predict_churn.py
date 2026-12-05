"""Score customers with the trained churn model.

Examples
--------
  python src/predict_churn.py                       # score the held-out test customers
  python src/predict_churn.py --input new.csv       # score any CSV in Telco format
  python src/predict_churn.py --customer-id 7590-VHVEG
  python src/predict_churn.py --input new.csv --output outputs/predictions/my_scores.csv

Input CSVs need the 19 Telco feature columns (``customerID`` and ``Churn`` are optional).
Note: customers that were used to train the model get optimistic scores; use the default
(hold-out) mode or ``customer_risk_scores.csv`` for honest, out-of-sample probabilities.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

import config
from src import data_cleaning, features

logger = logging.getLogger(__name__)


def load_model(model_dir: Path | str | None = None) -> dict:
    """Load the persisted model bundle (pipeline, threshold, metadata)."""
    path = (Path(model_dir) if model_dir else config.MODELS_DIR) / config.MODEL_PATH.name
    if not path.exists():
        raise FileNotFoundError(f"Model file '{path}' not found. Run `python main.py --step train` first.")
    return joblib.load(path)


def predict_dataframe(df: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    """Return ``df`` plus ChurnProbability, PredictedChurn and RiskLevel columns."""
    bundle = bundle or load_model()
    X = data_cleaning.prepare_for_prediction(df)
    proba = bundle["pipeline"].predict_proba(X[bundle["input_columns"]])[:, 1]
    out = df.copy().reset_index(drop=True)
    out["ChurnProbability"] = proba.round(4)
    out["PredictedChurn"] = ["Yes" if p >= bundle["threshold"] else "No" for p in proba]
    out["RiskLevel"] = features.risk_level(proba, bundle["threshold"])
    return out


def predict_single(record: dict, bundle: dict | None = None) -> dict:
    """Score one customer given as a dict of the 19 Telco feature values."""
    result = predict_dataframe(pd.DataFrame([record]), bundle).iloc[0]
    return {"churn_probability": float(result["ChurnProbability"]),
            "predicted_churn": result["PredictedChurn"], "risk_level": result["RiskLevel"]}


def _holdout_customers() -> pd.DataFrame:
    """Raw-format rows of the held-out test customers (never seen during training)."""
    df = data_cleaning.load_clean()
    X, y = features.build_xy(df)
    _, X_test, _, _ = features.split_data(X, y)
    out = df[df[config.ID_COL].isin(X_test.index)]
    return out[[config.ID_COL, *config.MODEL_INPUT_COLUMNS, config.TARGET]].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Predict customer churn")
    ap.add_argument("--input", help="CSV file with customers to score (default: held-out test set)")
    ap.add_argument("--customer-id", help="score one customer from the cleaned dataset")
    ap.add_argument("--output", help="where to save the scored CSV")
    args = ap.parse_args(argv)
    config.ensure_directories()
    try:
        bundle = load_model()
        if args.customer_id:
            df = data_cleaning.load_clean()
            match = df[df[config.ID_COL] == args.customer_id]
            if match.empty:
                raise ValueError(f"customerID '{args.customer_id}' not found in the cleaned dataset.")
            scored = predict_dataframe(match, bundle)
            logger.warning("This customer may have been part of the training data; "
                           "the score is therefore optimistic.")
        elif args.input:
            scored = predict_dataframe(pd.read_csv(args.input, dtype={config.ID_COL: str}), bundle)
        else:
            logger.info("No input given - scoring the held-out test customers.")
            scored = predict_dataframe(_holdout_customers(), bundle)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    out_path = Path(args.output) if args.output else config.PREDICTIONS_DIR / ("single_customer_prediction.csv" if args.customer_id else "churn_predictions.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_path, index=False, lineterminator="\n")
    counts = scored["RiskLevel"].value_counts().to_dict()
    logger.info("Scored %d customers (threshold %.2f) -> %s | risk tiers: %s",
                len(scored), bundle["threshold"], out_path, counts)
    cols = [c for c in (config.ID_COL, "ChurnProbability", "PredictedChurn", "RiskLevel") if c in scored.columns]
    if args.customer_id:
        print(scored[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    config.setup_logging()
    sys.exit(main())
