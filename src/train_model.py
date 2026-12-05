"""Train, tune and compare churn-prediction models.

Models      : Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
Imbalance   : class weights ('balanced') / balanced sample weights (Gradient Boosting)
Validation  : stratified K-fold cross-validation with grid-search hyper-parameter tuning
Selection   : best *cross-validated* ROC-AUC (never the test set, never accuracy alone)
Threshold   : decision threshold maximising F-beta on out-of-fold TRAINING predictions
Leakage     : all preprocessing sits inside the Pipeline and is fitted on training folds only

Usage:  python src/train_model.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

import config
from src import data_cleaning, features

logger = logging.getLogger(__name__)

SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision",
           "f1": "f1", "precision": "precision", "recall": "recall", "accuracy": "accuracy"}


def get_model_specs(quick: bool = False) -> dict[str, dict]:
    """Return estimator + hyper-parameter grid for every candidate model."""
    rs = config.RANDOM_STATE
    if quick:  # tiny grids so unit tests / smoke runs finish in seconds
        return {
            "Logistic Regression": dict(
                estimator=LogisticRegression(class_weight="balanced", max_iter=2000, random_state=rs),
                grid={"model__C": [0.1, 1.0]}, sample_weight=False),
            "Decision Tree": dict(
                estimator=DecisionTreeClassifier(class_weight="balanced", random_state=rs),
                grid={"model__max_depth": [4, 6]}, sample_weight=False),
            "Random Forest": dict(
                estimator=RandomForestClassifier(class_weight="balanced_subsample", random_state=rs, n_jobs=-1),
                grid={"model__n_estimators": [50], "model__max_depth": [8]}, sample_weight=False),
            "Gradient Boosting": dict(
                estimator=GradientBoostingClassifier(random_state=rs),
                grid={"model__n_estimators": [50], "model__max_depth": [2]}, sample_weight=True),
        }
    return {
        "Logistic Regression": dict(
            estimator=LogisticRegression(class_weight="balanced", max_iter=5000, random_state=rs),
            grid={"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}, sample_weight=False),
        "Decision Tree": dict(
            estimator=DecisionTreeClassifier(class_weight="balanced", random_state=rs),
            grid={"model__max_depth": [3, 4, 5, 6, 8],
                  "model__min_samples_leaf": [10, 25, 50],
                  "model__criterion": ["gini", "entropy"]}, sample_weight=False),
        "Random Forest": dict(
            estimator=RandomForestClassifier(class_weight="balanced_subsample", random_state=rs, n_jobs=-1),
            grid={"model__n_estimators": [200],
                  "model__max_depth": [6, 10],
                  "model__min_samples_leaf": [5],
                  "model__max_features": ["sqrt", 0.3]}, sample_weight=False),
        "Gradient Boosting": dict(
            estimator=GradientBoostingClassifier(random_state=rs),
            grid={"model__n_estimators": [150],
                  "model__learning_rate": [0.03, 0.1],
                  "model__max_depth": [2, 3],
                  "model__subsample": [0.8]}, sample_weight=True),
    }


def select_threshold(y_true: np.ndarray, proba: np.ndarray,
                     beta: float = config.THRESHOLD_BETA) -> tuple[float, float]:
    """Return ``(threshold, score)`` maximising F-beta over a fixed grid."""
    grid = np.arange(0.05, 0.96, config.THRESHOLD_GRID_STEP)
    scores = [fbeta_score(y_true, (proba >= t).astype(int), beta=beta, zero_division=0) for t in grid]
    best = int(np.argmax(scores))
    return round(float(grid[best]), 2), float(scores[best])


def _fit_params(spec: dict, y: pd.Series) -> dict:
    """Balanced sample weights for estimators that have no ``class_weight`` option."""
    if spec["sample_weight"]:
        return {"model__sample_weight": compute_sample_weight("balanced", y)}
    return {}


def train(quick: bool = False, data_path: Path | str | None = None,
          model_dir: Path | str | None = None, output_dir: Path | str | None = None) -> dict:
    """Run the full training workflow and persist models, metadata and risk scores."""
    config.ensure_directories()
    model_dir = Path(model_dir) if model_dir else config.MODELS_DIR
    output_dir = Path(output_dir) if output_dir else config.OUTPUTS_DIR
    pred_dir = output_dir / "predictions"
    for d in (model_dir, output_dir, pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = data_cleaning.load_clean(data_path)
    X, y = features.build_xy(df)
    X_train, X_test, y_train, y_test = features.split_data(X, y)
    logger.info("Split: train=%d (churn %.1f%%), test=%d (churn %.1f%%)",
                len(X_train), 100 * y_train.mean(), len(X_test), 100 * y_test.mean())

    folds = 3 if quick else config.CV_FOLDS
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)

    candidates: dict[str, dict] = {}
    cv_rows = []
    for name, spec in get_model_specs(quick).items():
        t0 = time.time()
        pipe = Pipeline([("preprocess", features.build_preprocessor(X_train)),
                         ("model", spec["estimator"])])
        search = GridSearchCV(pipe, spec["grid"], scoring=SCORING, refit=config.MODEL_SELECTION_METRIC,
                              cv=cv, n_jobs=1 if quick else -1, error_score="raise")
        fit_params = _fit_params(spec, y_train)
        search.fit(X_train, y_train, **fit_params)
        best_idx = search.best_index_
        res = search.cv_results_
        row = {"model": name, "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
               "fit_seconds": round(time.time() - t0, 1)}
        for m in SCORING:
            row[f"cv_{m}"] = float(res[f"mean_test_{m}"][best_idx])
            row[f"cv_{m}_std"] = float(res[f"std_test_{m}"][best_idx])
        # Out-of-fold probabilities on the TRAINING data -> decision threshold.
        oof = cross_val_predict(search.best_estimator_, X_train, y_train, cv=cv,
                                method="predict_proba", params=fit_params)[:, 1]
        threshold, oof_score = select_threshold(y_train.values, oof)
        row["threshold"] = threshold
        row[f"oof_f{config.THRESHOLD_BETA:g}_at_threshold"] = oof_score
        candidates[name] = {"pipeline": search.best_estimator_, "threshold": threshold,
                            "best_params": row["best_params"], "oof_proba": oof}
        cv_rows.append(row)
        logger.info("%-20s CV ROC-AUC=%.4f (+/-%.4f) PR-AUC=%.4f F1@0.5=%.4f | threshold=%.2f | %.1fs",
                    name, row["cv_roc_auc"], row["cv_roc_auc_std"], row["cv_average_precision"],
                    row["cv_f1"], threshold, row["fit_seconds"])

    cv_df = pd.DataFrame(cv_rows)
    cv_df["best_params"] = cv_df["best_params"].apply(json.dumps)
    cv_df.sort_values(f"cv_{config.MODEL_SELECTION_METRIC}", ascending=False).to_csv(
        output_dir / config.CV_RESULTS_PATH.name, index=False)

    best_name = max(cv_rows, key=lambda r: r[f"cv_{config.MODEL_SELECTION_METRIC}"])["model"]
    best = candidates[best_name]
    logger.info("Selected model: %s (best cross-validated %s)", best_name, config.MODEL_SELECTION_METRIC)

    bundle = {
        "pipeline": best["pipeline"], "threshold": best["threshold"], "model_name": best_name,
        "input_columns": list(config.MODEL_INPUT_COLUMNS), "best_params": best["best_params"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, model_dir / config.MODEL_PATH.name, compress=3)
    joblib.dump({n: {k: v for k, v in c.items() if k != "oof_proba"} for n, c in candidates.items()},
                model_dir / config.CANDIDATES_PATH.name, compress=3)

    # Out-of-sample risk scores for every customer: OOF for training rows, hold-out for test rows.
    test_proba = best["pipeline"].predict_proba(X_test)[:, 1]
    thr = best["threshold"]
    scores = pd.concat([
        pd.DataFrame({config.ID_COL: X_train.index, "ChurnProbability": best["oof_proba"],
                      "ScoreSource": "cross_validated_training"}),
        pd.DataFrame({config.ID_COL: X_test.index, "ChurnProbability": test_proba,
                      "ScoreSource": "held_out_test"}),
    ], ignore_index=True)
    scores["RiskLevel"] = features.risk_level(scores["ChurnProbability"], thr)
    scores["PredictedChurn"] = np.where(scores["ChurnProbability"] >= thr, "Yes", "No")
    scores["ChurnProbability"] = scores["ChurnProbability"].round(4)
    scores.to_csv(pred_dir / config.RISK_SCORES_PATH.name, index=False, lineterminator="\n")

    metadata = {
        "selected_model": best_name, "selection_metric": f"cross-validated {config.MODEL_SELECTION_METRIC}",
        "decision_threshold": thr, "threshold_objective": f"F{config.THRESHOLD_BETA:g} on out-of-fold training predictions",
        "best_params": best["best_params"],
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "train_churn_rate": float(y_train.mean()), "test_churn_rate": float(y_test.mean()),
        "cv_folds": folds, "random_state": config.RANDOM_STATE, "quick_mode": quick,
        "imbalance_handling": "class_weight='balanced' (balanced sample weights for Gradient Boosting)",
        "sklearn_version": sklearn.__version__, "trained_at": bundle["trained_at"],
        "cv_results": cv_rows,
    }
    (model_dir / config.MODEL_METADATA_PATH.name).write_text(json.dumps(metadata, indent=2, default=str),
                                                             encoding="utf-8")
    logger.info("Saved model bundle -> %s", model_dir / config.MODEL_PATH.name)
    return metadata


if __name__ == "__main__":
    config.setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="tiny grids / 3-fold CV (smoke test)")
    args = ap.parse_args()
    try:
        train(quick=args.quick)
    except (FileNotFoundError, data_cleaning.DatasetValidationError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
