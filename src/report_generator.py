"""Generate reports/Customer_Churn_Analysis_Report.pdf and reports/business_insights.md.

Everything in the report is computed from the cleaned dataset and the saved model artefacts
(data_quality_report.json, model_metadata.json, model_evaluation.json, model_comparison.csv).
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import date
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

import config
from src import data_cleaning, insights

logger = logging.getLogger(__name__)
NAVY, BLUE, CYAN, CORAL, LIGHT = (colors.HexColor(c) for c in (
    config.COLOR_NAVY, config.COLOR_BLUE, config.COLOR_CYAN, config.COLOR_CHURN, config.COLOR_LIGHT))


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def _load_artifacts() -> dict:
    """Read model artefacts; every one is required for a complete report."""
    needed = {"quality": config.QUALITY_REPORT_PATH, "metadata": config.MODEL_METADATA_PATH,
              "evaluation": config.MODEL_EVALUATION_PATH}
    missing = [str(p) for p in needed.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot build report - missing {missing}. Run the earlier pipeline steps first.")
    return {k: json.loads(p.read_text(encoding="utf-8")) for k, p in needed.items()}


# --------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------
def build_markdown(df: pd.DataFrame, art: dict) -> str:
    k, ins = insights.kpis(df), insights.build_insights(df)
    ev, meta = art["evaluation"], art["metadata"]
    m = ev["selected_metrics_tuned_threshold"]
    lines = [f"# Customer Churn - Business Insights\n",
             f"_Generated {date.today().isoformat()} from the IBM Telco Customer Churn dataset ({k['total_customers']:,} customers). "
             "Every figure below is computed from the data; nothing is hard-coded._\n",
             "## Headline numbers\n",
             "| KPI | Value |", "|---|---|",
             f"| Total customers | {k['total_customers']:,} |", f"| Churned customers | {k['churned_customers']:,} |",
             f"| Retained customers | {k['retained_customers']:,} |", f"| Churn rate | {_pct(k['churn_rate'])} |",
             f"| Average monthly charges | ${k['avg_monthly_charges']:.2f} |", f"| Average tenure | {k['avg_tenure']:.1f} months |",
             f"| Monthly revenue held by churned customers | ${ins['revenue']['monthly_revenue_churned']:,.0f} "
             f"({_pct(ins['revenue']['share_of_monthly_revenue_churned'])}) |", "", "## Key findings\n"]
    lines += [f"{i}. {f}" for i, f in enumerate(insights.key_findings(df), 1)]
    lines += ["", "## Churn rate by segment\n"]
    for col, title in (("Contract", "Contract"), ("InternetService", "Internet service"), ("PaymentMethod", "Payment method"),
                       ("TenureGroup", "Tenure group"), ("CustomerSegment", "Customer segment")):
        t = insights.churn_table(df, col)
        lines += [f"**{title}**\n", f"| {title} | Customers | Churned | Churn rate |", "|---|---:|---:|---:|"]
        lines += [f"| {getattr(r, col)} | {int(r.customers):,} | {int(r.churned):,} | {_pct(r.churn_rate)} |" for r in t.itertuples()] + [""]
    lines += ["## Machine-learning model\n",
              f"* Selected model: **{ev['selected_model']}**, chosen by the best cross-validated ROC-AUC "
              f"({meta['cv_folds']}-fold stratified CV on the training set), not by accuracy.",
              f"* Hold-out test set ({ev['n_test']:,} customers): ROC-AUC **{m['roc_auc']:.3f}**, PR-AUC {m['pr_auc']:.3f}, "
              f"precision {m['precision']:.3f}, recall {m['recall']:.3f}, F1 {m['f1']:.3f}, accuracy {m['accuracy']:.3f} "
              f"at a decision threshold of {m['threshold']:.2f} (chosen on out-of-fold training predictions).",
              "* Top drivers (permutation importance on the test set): " +
              ", ".join(f"{r['feature']} ({r['importance_mean']:.3f})" for r in ev["feature_importance_top10"][:6]) + ".", ""]
    if ev.get("risk_tier_validation"):
        lines += ["| Model risk tier | Customers | Actual churn rate |", "|---|---:|---:|"]
        lines += [f"| {r['RiskLevel']} | {int(r['customers']):,} | {_pct(r['churn_rate'])} |" for r in ev["risk_tier_validation"]] + [""]
    lines += ["## Recommendations\n"]
    for i, rec in enumerate(insights.recommendations(df), 1):
        lines += [f"{i}. **[{rec['priority']}] {rec['title']}** - {rec['evidence']} _Action:_ {rec['action']}"]
    lines += ["", "## Caveats\n",
              "* The data is a single snapshot with no calendar dates, so churn *trends* are expressed over customer tenure, not time.",
              "* Relationships (e.g. tech support vs churn) are associations; test interventions with a controlled experiment before scaling.",
              "* Class imbalance (about 1 in 4 customers churn) is handled with class weights, so predicted probabilities are not calibrated "
              "absolute probabilities - use them to rank customers.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# PDF report
# --------------------------------------------------------------------------
def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontName="Helvetica-Bold", fontSize=30, leading=36, textColor=colors.white, alignment=TA_CENTER),
        "subtitle": ParagraphStyle("st", parent=base["Normal"], fontSize=14, leading=18, textColor=colors.HexColor("#CFE7FF"), alignment=TA_CENTER),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=18, textColor=NAVY, spaceBefore=6, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=13, textColor=BLUE, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontName="Helvetica", fontSize=10, leading=14.5, textColor=colors.HexColor("#1C2A3F"), spaceAfter=5),
        "bullet": ParagraphStyle("bl", parent=base["BodyText"], fontName="Helvetica", fontSize=10, leading=14, leftIndent=14, bulletIndent=3, spaceAfter=3),
        "caption": ParagraphStyle("c", parent=base["Italic"], fontSize=8.5, leading=11, textColor=colors.HexColor("#5B6B82"), alignment=TA_CENTER, spaceAfter=8),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontSize=8.5, leading=11),
    }


def _table(data: list[list], col_widths: list[float], style: dict, header: bool = True) -> Table:
    rows = [[Paragraph(str(c), style["cell"]) if isinstance(c, str) else c for c in r] for r in data]
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    cmds = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D3E0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(cmds))
    return t


def _hdr(text: str) -> str:
    return f'<font color="white"><b>{text}</b></font>'


def _figure(name: str, width_cm: float, caption: str, st: dict):
    path = config.FIGURES_DIR / name
    if not path.exists():
        return Spacer(1, 0)
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    width = width_cm * cm
    return KeepTogether([Image(str(path), width=width, height=width * h / w), Paragraph(caption, st["caption"])])


def _cover(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, w, h, fill=1, stroke=0)
    canvas.setFillColor(BLUE)
    canvas.rect(0, h * 0.30, w, 0.9 * cm, fill=1, stroke=0)
    canvas.setFillColor(CYAN)
    canvas.rect(0, h * 0.30 - 0.35 * cm, w, 0.35 * cm, fill=1, stroke=0)
    canvas.restoreState()


def _page(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(CYAN)
    canvas.setLineWidth(1.5)
    canvas.line(2 * cm, h - 1.5 * cm, w - 2 * cm, h - 1.5 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#5B6B82"))
    canvas.drawString(2 * cm, h - 1.2 * cm, "Customer Churn Analysis & Prediction")
    canvas.drawRightString(w - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.drawString(2 * cm, 1.2 * cm, "IBM Telco Customer Churn dataset")
    canvas.restoreState()


def build_pdf(df: pd.DataFrame, art: dict, path: Path) -> None:
    st = _styles()
    k, ins = insights.kpis(df), insights.build_insights(df)
    ev, meta, quality = art["evaluation"], art["metadata"], art["quality"]
    m, m05 = ev["selected_metrics_tuned_threshold"], ev["selected_metrics_default_threshold"]
    W = A4[0] - 4 * cm
    S: list = []

    # Cover
    S += [Spacer(1, 7 * cm), Paragraph("Customer Churn<br/>Analysis &amp; Prediction", st["title"]), Spacer(1, 0.6 * cm),
          Paragraph("Why customers leave, who is likely to leave next, and what to do about it", st["subtitle"]),
          Spacer(1, 9 * cm),
          Paragraph(f"IBM Telco Customer Churn dataset | {k['total_customers']:,} customers | {date.today():%B %Y}", st["subtitle"]),
          PageBreak()]

    # 1 Executive summary
    S += [Paragraph("1. Executive Summary", st["h1"]),
          Paragraph(f"The telecom provider in this dataset lost <b>{k['churned_customers']:,}</b> of its <b>{k['total_customers']:,}</b> customers, "
                    f"a churn rate of <b>{_pct(k['churn_rate'])}</b>. Those customers carried <b>${ins['revenue']['monthly_revenue_churned']:,.0f}</b> of monthly "
                    f"recurring revenue ({_pct(ins['revenue']['share_of_monthly_revenue_churned'])} of the total). This report analyses who churns and why, "
                    f"and presents a machine-learning model ({ev['selected_model']}) that ranks customers by churn risk.", st["body"])]
    kpi_data = [[_hdr(h) for h in ("Total customers", "Churned", "Retained", "Churn rate", "Avg monthly charge", "Avg tenure")],
                [f"{k['total_customers']:,}", f"{k['churned_customers']:,}", f"{k['retained_customers']:,}", _pct(k["churn_rate"]),
                 f"${k['avg_monthly_charges']:.2f}", f"{k['avg_tenure']:.1f} mo"]]
    S += [_table(kpi_data, [W / 6] * 6, st), Spacer(1, 8), Paragraph("Headline findings", st["h2"])]
    for f in insights.key_findings(df)[1:6]:
        S.append(Paragraph(f, st["bullet"], bulletText="\u2022"))
    S += [Paragraph(f"<b>Model performance (hold-out test set):</b> ROC-AUC {m['roc_auc']:.3f}; at the tuned threshold it identifies "
                    f"{_pct(m['recall'], 0)} of churners (recall) with {_pct(m['precision'], 0)} precision.", st["body"]), PageBreak()]

    # 2 Business problem
    S += [Paragraph("2. Business Problem", st["h1"]),
          Paragraph("Acquiring a new customer typically costs more than keeping an existing one, so understanding churn directly protects recurring revenue. "
                    "The objectives of this project are to (1) measure churn and retention, (2) identify the customer attributes and behaviours associated with "
                    "leaving, (3) predict which customers are most likely to leave, and (4) turn the findings into concrete retention actions.", st["body"]),
          Paragraph("3. Dataset Overview", st["h1"]),
          Paragraph(f"The IBM Telco Customer Churn sample dataset contains <b>{quality['shape_raw'][0]:,} customers</b> and <b>{quality['shape_raw'][1]} columns</b>: "
                    "demographics (gender, senior citizen, partner, dependents), account information (tenure, contract, billing, payment method, monthly and total charges), "
                    "subscribed services (phone, multiple lines, internet, security, backup, device protection, tech support, streaming) and the target variable "
                    f"<i>Churn</i> (Yes = left within the last month). {_pct(k['churn_rate'])} of customers churned, so the classes are imbalanced "
                    f"({quality['churn_counts']['No']:,} retained vs {quality['churn_counts']['Yes']:,} churned).", st["body"])]

    # 4 Cleaning
    tc, dup, cons, outl = quality["total_charges"], quality["duplicates_removed"], quality["consistency_checks"], quality["outliers_iqr"]
    hard = sum(v for kk, v in cons.items() if not kk.startswith("info_"))
    steps = [[_hdr("Step"), _hdr("Method"), _hdr("Result")],
             ["Load & validate", "Schema, allowed category values, unique IDs checked automatically", f"{quality['shape_raw'][0]:,} rows x {quality['shape_raw'][1]} columns; {len(quality['validation']['warnings'])} warnings"],
             ["TotalCharges", "Converted text to numeric; blanks imputed as 0 when tenure = 0 (new customers not yet billed)",
              f"{tc['non_numeric_or_blank_before']} blank values found, {tc['imputed_as_zero_new_customers']} set to 0, {tc['imputed_as_tenure_x_monthly']} estimated"],
             ["Missing values", "Column-wise count before and after cleaning", f"{sum(quality['missing_values_after'].values())} missing values remain"],
             ["Duplicates", "Full-row and customerID duplicates removed", f"{dup['full_row']} full-row, {dup['duplicate_customer_id']} duplicate IDs"],
             ["Consistency", "Phone / internet service vs dependent columns, tenure vs charges, binary flags", f"{hard} hard inconsistencies"],
             ["Outliers", "1.5 x IQR rule on tenure, MonthlyCharges, TotalCharges (reported, not removed)",
              ", ".join(f"{c}: {v['n_outliers']}" for c, v in outl.items())],
             ["Derived columns", "ChurnFlag, TenureGroup, MonthlyChargesBand, SeniorCitizenLabel, CustomerSegment", "Used for SQL, Power BI and dashboards"],
             ["Encoding", "Binary -> 0/1, multi-class -> one-hot (reference file); the ML pipeline encodes inside cross-validation", f"{quality['shape_clean'][0]:,} clean rows saved to data/processed/"]]
    S += [Paragraph("4. Data Cleaning Methodology", st["h1"]), _table(steps, [3 * cm, W - 8.5 * cm, 5.5 * cm], st), PageBreak()]

    # 5 EDA
    S += [Paragraph("5. Exploratory Data Analysis", st["h1"]),
          _figure("01_churn_distribution.png", 13, "Figure 1 - Churned vs retained customers.", st),
          _figure("05_churn_by_contract.png", 15, "Figure 2 - Churn by contract type.", st),
          _figure("08_churn_by_tenure_group.png", 15, "Figure 3 - Churn by tenure group.", st), PageBreak(),
          _figure("07_churn_by_internet_service.png", 15, "Figure 4 - Churn by internet service.", st),
          _figure("06_churn_by_payment_method.png", 15, "Figure 5 - Churn by payment method.", st),
          _figure("10_churn_by_monthly_charges.png", 16, "Figure 6 - Monthly charges: histogram, density and box plot by churn status.", st), PageBreak(),
          _figure("15_churn_by_tech_support.png", 15, "Figure 7 - Churn by tech support.", st),
          _figure("04_churn_by_senior_citizen.png", 15, "Figure 8 - Churn by senior-citizen status.", st),
          _figure("03_churn_by_gender.png", 15, "Figure 9 - Churn by gender.", st), PageBreak(),
          _figure("18_correlation_heatmap_numeric.png", 9, "Figure 10 - Correlation heatmap of numeric features.", st),
          _figure("19_correlation_with_churn.png", 12, "Figure 11 - Encoded features most correlated with churn.", st), PageBreak()]

    # 6 Findings
    S += [Paragraph("6. Customer Churn Findings", st["h1"])]
    for f in insights.key_findings(df):
        S.append(Paragraph(f, st["bullet"], bulletText="\u2022"))
    rows = [[_hdr("Segment"), _hdr("Customers"), _hdr("Churned"), _hdr("Churn rate")]]
    t = insights.churn_table(df, "CustomerSegment", config.CUSTOMER_SEGMENTS)
    rows += [[r.CustomerSegment, f"{int(r.customers):,}", f"{int(r.churned):,}", _pct(r.churn_rate)] for r in t.itertuples()]
    S += [Spacer(1, 6), Paragraph("Customer segments", st["h2"]), _table(rows, [W * 0.5, W * 0.17, W * 0.15, W * 0.18], st), Spacer(1, 6),
          _figure("22_insight_segments_and_revenue.png", 16, "Figure 12 - Segment churn rates and monthly revenue by contract.", st),
          _figure("23_insight_high_risk_segments.png", 15, "Figure 13 - Highest-risk customer segments.", st),
          _figure("21_insight_churn_heatmaps.png", 16, "Figure 14 - Churn rate (%) by contract x tenure and contract x internet service.", st), PageBreak()]

    # 7 ML
    cvdf = pd.DataFrame(meta["cv_results"])
    cv_rows = [[_hdr(h) for h in ("Model", "CV ROC-AUC", "CV PR-AUC", "CV F1", "CV Recall", "Threshold")]]
    cv_rows += [[r.model + (" *" if r.model == ev["selected_model"] else ""), f"{r.cv_roc_auc:.3f} +/- {r.cv_roc_auc_std:.3f}", f"{r.cv_average_precision:.3f}",
                 f"{r.cv_f1:.3f}", f"{r.cv_recall:.3f}", f"{r.threshold:.2f}"] for r in cvdf.sort_values("cv_roc_auc", ascending=False).itertuples()]
    test = pd.DataFrame(ev["all_models"])
    test = test[test.operating_point == "tuned_threshold"]
    te_rows = [[_hdr(h) for h in ("Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC")]]
    te_rows += [[r.model + (" *" if r.model == ev["selected_model"] else ""), f"{r.accuracy:.3f}", f"{r.precision:.3f}", f"{r.recall:.3f}",
                 f"{r.f1:.3f}", f"{r.roc_auc:.3f}", f"{r.pr_auc:.3f}"] for r in test.itertuples()]
    S += [Paragraph("7. Machine Learning Results", st["h1"]),
          Paragraph("<b>Method.</b> The cleaned data was split 80/20 (stratified, seed 42). Four algorithms - Logistic Regression, Decision Tree, Random Forest and "
                    "Gradient Boosting - were tuned with grid search and stratified "
                    f"{meta['cv_folds']}-fold cross-validation on the training set only. Imputation, scaling and one-hot encoding live inside a scikit-learn Pipeline, so they are fitted on "
                    "training folds only (no leakage). Class imbalance is handled with balanced class/sample weights. The winner is chosen by cross-validated ROC-AUC rather than "
                    "accuracy, and the decision threshold is tuned on out-of-fold training predictions to maximise F1. The test set was used once, for the final comparison.", st["body"]),
          Paragraph("Cross-validation results (training set)", st["h2"]), _table(cv_rows, [W * 0.26, W * 0.2, W * 0.14, W * 0.12, W * 0.14, W * 0.14], st),
          Paragraph("* selected model", st["caption"]),
          Paragraph("Hold-out test results (tuned thresholds)", st["h2"]), _table(te_rows, [W * 0.26, W * 0.12, W * 0.12, W * 0.12, W * 0.12, W * 0.13, W * 0.13], st),
          Spacer(1, 6),
          Paragraph(f"<b>{ev['selected_model']}</b> reaches ROC-AUC {m['roc_auc']:.3f} on the {ev['n_test']:,} unseen customers. At the tuned threshold ({m['threshold']:.2f}) it "
                    f"flags {_pct(m['predicted_positive_rate'], 0)} of customers, catching {m['tp']:,} of {m['tp'] + m['fn']:,} churners (recall {_pct(m['recall'])}) at "
                    f"{_pct(m['precision'])} precision. At the default 0.5 threshold accuracy is {_pct(m05['accuracy'])} with recall {_pct(m05['recall'])} - accuracy alone would "
                    f"be misleading because {_pct(1 - ev['test_churn_rate'])} of customers do not churn.", st["body"]), PageBreak(),
          _figure("model_roc_pr_curves.png", 16.5, "Figure 15 - ROC and Precision-Recall curves on the test set.", st),
          _figure("model_confusion_matrices.png", 12.5, "Figure 16 - Confusion matrices for all models at their tuned thresholds.", st), PageBreak()]

    # 8 Factors
    imp_rows = [[_hdr("Rank"), _hdr("Feature"), _hdr("Importance (drop in ROC-AUC)")]]
    imp_rows += [[str(i + 1), r["feature"], f"{r['importance_mean']:.4f} +/- {r['importance_std']:.4f}"] for i, r in enumerate(ev["feature_importance_top10"])]
    S += [Paragraph("8. Important Churn Factors", st["h1"]),
          Paragraph("Permutation importance measures how much the model's test ROC-AUC drops when one raw input column is shuffled, so it reflects real predictive value on unseen data.", st["body"]),
          _table(imp_rows, [1.5 * cm, W * 0.5, W * 0.35], st), Spacer(1, 6),
          _figure("feature_importance.png", 12.5, "Figure 17 - Permutation feature importance.", st)]
    if ev.get("risk_tier_validation"):
        tiers = ev["risk_tier_validation"]
        S += [Paragraph("Do the risk tiers work?", st["h2"]),
              Paragraph("Every customer received an out-of-sample score (cross-validated for training rows, hold-out for test rows). The actual churn rate rises sharply with the tier: " +
                        ", ".join(f"{r['RiskLevel']} {_pct(r['churn_rate'])} (n={int(r['customers']):,})" for r in tiers) + ".", st["body"])]
    S.append(PageBreak())

    # 9/10 Strategies and recommendations
    S += [Paragraph("9. Customer Retention Strategies", st["h1"]),
          Paragraph("The strategies below follow directly from the segments and drivers above. Combine <b>structural</b> levers (contracts, payment method, bundles) with "
                    "<b>targeted</b> levers (outreach to customers the model scores as high risk).", st["body"]),
          Paragraph("10. Business Recommendations", st["h1"])]
    rec_rows = [[_hdr("Priority"), _hdr("Recommendation"), _hdr("Evidence from the data"), _hdr("Suggested action")]]
    rec_rows += [[r["priority"], f"<b>{r['title']}</b>", r["evidence"], r["action"]] for r in insights.recommendations(df)]
    S += [_table(rec_rows, [1.6 * cm, W * 0.24, W * 0.30, W * 0.36 - 0.5 * cm], st), PageBreak()]

    # 11 Conclusion
    seg = insights.top_risk_segments(df, min_customers=100, top=1).iloc[0]
    S += [Paragraph("11. Conclusion", st["h1"]),
          Paragraph(f"Churn is not random. It concentrates among month-to-month customers, in the first year of the relationship, on fiber-optic service and among electronic-check payers; "
                    f"the single riskiest large segment ({seg['Contract']} + {seg['InternetService']} + {seg['PaymentMethod']}) churns at {_pct(seg['churn_rate'])}. "
                    f"A {ev['selected_model']} model separates churners from loyal customers well (test ROC-AUC {m['roc_auc']:.3f}) and can be used to prioritise retention outreach. "
                    "The next steps are to pilot the high-priority actions with a control group, measure the retention uplift, and retrain the model regularly.", st["body"]),
          Paragraph("Limitations", st["h2"])]
    for text in ("The dataset is a single snapshot without dates, so time trends cannot be analysed; tenure is used as the lifecycle axis.",
                 "Findings are associations, not causal effects. Validate interventions with experiments.",
                 "Class weighting makes predicted probabilities useful for ranking but not calibrated as absolute probabilities.",
                 "Model performance is measured on one hold-out split of a public sample dataset; performance on a live customer base should be monitored and may differ."):
        S.append(Paragraph(text, st["bullet"], bulletText="\u2022"))

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2.2 * cm, bottomMargin=2 * cm,
                            title="Customer Churn Analysis & Prediction", author="Customer Churn Analysis Project")
    doc.build(S, onFirstPage=_cover, onLaterPages=_page)


def generate() -> tuple[Path, Path]:
    """Create the PDF and Markdown reports and return their paths."""
    config.ensure_directories()
    art = _load_artifacts()
    df = data_cleaning.load_clean()
    config.BUSINESS_INSIGHTS_PATH.write_text(build_markdown(df, art), encoding="utf-8")
    build_pdf(df, art, config.REPORT_PDF_PATH)
    logger.info("Reports written: %s, %s", config.REPORT_PDF_PATH.name, config.BUSINESS_INSIGHTS_PATH.name)
    return config.REPORT_PDF_PATH, config.BUSINESS_INSIGHTS_PATH


if __name__ == "__main__":
    config.setup_logging()
    try:
        generate()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
