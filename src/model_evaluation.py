"""Evaluate the saved candidate models on the held-out test set.

Reproduces the exact train/test split used in training (same seed, stratified), then
computes Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC and the confusion matrix for every
model, draws ROC / Precision-Recall / confusion-matrix charts and permutation importance.

Usage:  python src/model_evaluation.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

import config
from src import data_cleaning, features
from src.plot_style import CHURN_PALETTE, apply_theme, save_fig

logger = logging.getLogger(__name__)
MODEL_COLORS = [config.COLOR_BLUE, config.COLOR_CYAN, config.COLOR_NAVY, config.COLOR_CHURN]


def compute_metrics(y_true, proba, threshold: float) -> dict:
    """Standard binary-classification metrics at a given decision threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_positive_rate": float(pred.mean()),
    }


def _plot_confusion(ax, m: dict, title: str) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.0%})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else config.COLOR_NAVY, fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1], ["Retained", "Churned"])
    ax.set_yticks([0, 1], ["Retained", "Churned"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=11)
    ax.grid(False)


def evaluate(model_dir: Path | str | None = None, output_dir: Path | str | None = None,
             data_path: Path | str | None = None, importance_repeats: int = 10) -> dict:
    """Evaluate every saved candidate on the hold-out set and write tables/figures/JSON."""
    model_dir = Path(model_dir) if model_dir else config.MODELS_DIR
    output_dir = Path(output_dir) if output_dir else config.OUTPUTS_DIR
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    apply_theme()

    cand_path = model_dir / config.CANDIDATES_PATH.name
    bundle_path = model_dir / config.MODEL_PATH.name
    if not cand_path.exists() or not bundle_path.exists():
        raise FileNotFoundError("Trained models not found. Run `python main.py --step train` first.")
    candidates = joblib.load(cand_path)
    bundle = joblib.load(bundle_path)
    best_name = bundle["model_name"]

    df = data_cleaning.load_clean(data_path)
    X, y = features.build_xy(df)
    _, X_test, _, y_test = features.split_data(X, y)

    rows, probas = [], {}
    for name, cand in candidates.items():
        proba = cand["pipeline"].predict_proba(X_test)[:, 1]
        probas[name] = proba
        for label, thr in (("default_0.5", 0.5), ("tuned_threshold", cand["threshold"])):
            rows.append({"model": name, "operating_point": label, **compute_metrics(y_test, proba, thr)})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / config.MODEL_COMPARISON_PATH.name, index=False)

    # ---- Figures ---------------------------------------------------------------
    names = list(candidates)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for color, name in zip(MODEL_COLORS, names):
        fpr, tpr, _ = roc_curve(y_test, probas[name])
        axes[0].plot(fpr, tpr, color=color, lw=2.2 if name == best_name else 1.5,
                     label=f"{name} (AUC {roc_auc_score(y_test, probas[name]):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, probas[name])
        axes[1].plot(rec, prec, color=color, lw=2.2 if name == best_name else 1.5,
                     label=f"{name} (AP {average_precision_score(y_test, probas[name]):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color=config.COLOR_GREY, label="Chance")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    axes[1].axhline(float(y_test.mean()), ls="--", color=config.COLOR_GREY, label="No-skill baseline")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)")
    for ax in axes:
        ax.legend(loc="best", fontsize=9)
    save_fig(fig, "model_roc_pr_curves.png", fig_dir)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    for ax, name in zip(axes.ravel(), names):
        m = comparison[(comparison.model == name) & (comparison.operating_point == "tuned_threshold")].iloc[0].to_dict()
        _plot_confusion(ax, m, f"{name}{' (selected)' if name == best_name else ''}\nthreshold {m['threshold']:.2f}")
    fig.suptitle("Confusion matrices at tuned thresholds (test set)", fontweight="bold", color=config.COLOR_NAVY)
    save_fig(fig, "model_confusion_matrices.png", fig_dir)

    best_proba = probas[best_name]
    best_thr = bundle["threshold"]
    best_metrics = compute_metrics(y_test, best_proba, best_thr)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    _plot_confusion(ax, best_metrics, f"{best_name}\nConfusion matrix (threshold {best_thr:.2f})")
    save_fig(fig, "best_model_confusion_matrix.png", fig_dir)

    thr_grid = np.arange(0.05, 0.96, 0.01)
    curves = {k: [] for k in ("precision", "recall", "f1")}
    for t in thr_grid:
        mm = compute_metrics(y_test, best_proba, t)
        for k in curves:
            curves[k].append(mm[k])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for (k, vals), color in zip(curves.items(), (config.COLOR_BLUE, config.COLOR_CHURN, config.COLOR_CYAN)):
        ax.plot(thr_grid, vals, label=k.capitalize() if k != "f1" else "F1", color=color, lw=2)
    ax.axvline(best_thr, ls="--", color=config.COLOR_NAVY, label=f"Chosen threshold {best_thr:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", title=f"Threshold trade-off - {best_name} (test set)")
    ax.legend()
    save_fig(fig, "threshold_analysis.png", fig_dir)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for label, color in (("No", config.COLOR_RETAINED), ("Yes", config.COLOR_CHURN)):
        ax.hist(best_proba[(y_test.values == (label == "Yes"))], bins=30, alpha=0.65, color=color,
                label="Churned" if label == "Yes" else "Retained", density=True)
    ax.axvline(best_thr, ls="--", color=config.COLOR_NAVY)
    ax.set(xlabel="Predicted churn probability", ylabel="Density", title="Score distribution by actual outcome (test set)")
    ax.legend()
    save_fig(fig, "score_distribution.png", fig_dir)

    # Permutation importance on RAW input columns (feature engineering is inside the pipeline).
    imp = permutation_importance(bundle["pipeline"], X_test, y_test, scoring="roc_auc",
                                 n_repeats=importance_repeats, random_state=config.RANDOM_STATE, n_jobs=1)
    importance = (pd.DataFrame({"feature": X_test.columns, "importance_mean": imp.importances_mean,
                                "importance_std": imp.importances_std})
                  .sort_values("importance_mean", ascending=False).reset_index(drop=True))
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=config.COLOR_BLUE,
            ecolor=config.COLOR_GREY)
    ax.set(xlabel="Drop in test ROC-AUC when the feature is shuffled",
           title=f"Permutation feature importance - {best_name}")
    save_fig(fig, "feature_importance.png", fig_dir)

    # Logistic-regression coefficients: signed, interpretable view of churn drivers.
    coef_table = None
    if "Logistic Regression" in candidates:
        lr_pipe = candidates["Logistic Regression"]["pipeline"]
        names_enc = features.get_feature_names(lr_pipe)
        coefs = pd.Series(lr_pipe.named_steps["model"].coef_.ravel(), index=names_enc).sort_values()
        coef_table = {"strongest_increase_churn": coefs.tail(8)[::-1].round(3).to_dict(),
                      "strongest_decrease_churn": coefs.head(8).round(3).to_dict()}
        sel = pd.concat([coefs.head(8), coefs.tail(8)])
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(sel.index, sel.values, color=[config.COLOR_CHURN if v > 0 else config.COLOR_BLUE for v in sel])
        ax.axvline(0, color=config.COLOR_NAVY, lw=1)
        ax.set(xlabel="Standardised coefficient (log-odds)", title="Logistic regression - strongest churn drivers")
        save_fig(fig, "logistic_regression_coefficients.png", fig_dir)

    # Do the risk tiers separate churners from loyal customers? (all out-of-sample scores)
    risk_summary = None
    risk_path = output_dir / "predictions" / config.RISK_SCORES_PATH.name
    if risk_path.exists():
        scores = pd.read_csv(risk_path, dtype={config.ID_COL: str}).merge(
            df[[config.ID_COL, config.TARGET_FLAG]], on=config.ID_COL)
        tier = (scores.groupby("RiskLevel")[config.TARGET_FLAG].agg(customers="size", churned="sum", churn_rate="mean")
                .reindex(["Low", "Medium", "High"]).reset_index())
        risk_summary = tier.to_dict(orient="records")
        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        bars = ax.bar(tier["RiskLevel"], tier["churn_rate"] * 100,
                      color=[config.COLOR_CYAN, config.COLOR_BLUE, config.COLOR_CHURN])
        for b, (_, r) in zip(bars, tier.iterrows()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{r.churn_rate:.0%}\n(n={int(r.customers):,})",
                    ha="center", fontsize=10)
        ax.set(ylabel="Actual churn rate (%)", ylim=(0, max(tier["churn_rate"]) * 100 * 1.25),
               title="Actual churn rate by model risk tier")
        save_fig(fig, "risk_tier_validation.png", fig_dir)

    result = {
        "selected_model": best_name,
        "selected_threshold": best_thr,
        "n_test": int(len(y_test)),
        "test_churn_rate": float(y_test.mean()),
        "selected_metrics_tuned_threshold": best_metrics,
        "selected_metrics_default_threshold": compute_metrics(y_test, best_proba, 0.5),
        "all_models": comparison.to_dict(orient="records"),
        "feature_importance_top10": importance.head(10).to_dict(orient="records"),
        "logistic_regression_coefficients": coef_table,
        "risk_tier_validation": risk_summary,
    }
    (output_dir / config.MODEL_EVALUATION_PATH.name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Selected model %s | test ROC-AUC %.4f | precision %.3f recall %.3f F1 %.3f @thr %.2f",
                best_name, best_metrics["roc_auc"], best_metrics["precision"], best_metrics["recall"],
                best_metrics["f1"], best_thr)
    return result


if __name__ == "__main__":
    config.setup_logging()
    try:
        evaluate()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
