"""Business-insight calculations shared by the EDA, report generator and Streamlit app.

Every number returned here is computed from the cleaned dataset (and, when available, the
model-evaluation JSON). Nothing is hard-coded: sentences are assembled from the data, and
direction words ("higher"/"lower") are chosen by comparing the computed values.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config

CATEGORY_COLUMNS = [
    "gender", "SeniorCitizenLabel", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "TenureGroup", "MonthlyChargesBand", "CustomerSegment",
]


def kpis(df: pd.DataFrame) -> dict:
    """Headline KPIs (same definitions as the Power BI DAX measures)."""
    total = int(df[config.ID_COL].nunique())
    churned = int((df[config.TARGET] == "Yes").sum())
    return {
        "total_customers": total,
        "churned_customers": churned,
        "retained_customers": total - churned,
        "churn_rate": churned / total if total else 0.0,
        "avg_monthly_charges": float(df["MonthlyCharges"].mean()) if total else 0.0,
        "avg_tenure": float(df["tenure"].mean()) if total else 0.0,
    }


def churn_table(df: pd.DataFrame, col: str, order: list[str] | None = None) -> pd.DataFrame:
    """Customers / churners / churn rate for each category of ``col``."""
    g = df.groupby(col, observed=True).agg(customers=(config.ID_COL, "size"),
                                           churned=(config.TARGET_FLAG, "sum"),
                                           avg_monthly_charges=("MonthlyCharges", "mean"))
    g["retained"] = g["customers"] - g["churned"]
    g["churn_rate"] = g["churned"] / g["customers"]
    g["share_of_customers"] = g["customers"] / g["customers"].sum()
    total_churn = g["churned"].sum()
    g["share_of_churners"] = g["churned"] / total_churn if total_churn else 0.0
    if order:
        g = g.reindex([o for o in order if o in g.index])
    return g.reset_index()


def top_risk_segments(df: pd.DataFrame, cols=("Contract", "InternetService", "PaymentMethod"),
                      min_customers: int = 50, top: int = 10) -> pd.DataFrame:
    """Highest-churn combinations of ``cols`` with at least ``min_customers`` customers."""
    g = df.groupby(list(cols)).agg(customers=(config.ID_COL, "size"), churned=(config.TARGET_FLAG, "sum")).reset_index()
    g["churn_rate"] = g["churned"] / g["customers"]
    g = g[g["customers"] >= min_customers].sort_values(["churn_rate", "customers"], ascending=False)
    return g.head(top).reset_index(drop=True)


def revenue_summary(df: pd.DataFrame) -> dict:
    """Recurring-revenue view: how much monthly revenue sits with churned customers."""
    total = float(df["MonthlyCharges"].sum())
    lost = float(df.loc[df[config.TARGET] == "Yes", "MonthlyCharges"].sum())
    return {"monthly_revenue_total": total, "monthly_revenue_churned": lost,
            "share_of_monthly_revenue_churned": lost / total if total else 0.0,
            "avg_monthly_charges_churned": float(df.loc[df[config.TARGET] == "Yes", "MonthlyCharges"].mean()),
            "avg_monthly_charges_retained": float(df.loc[df[config.TARGET] == "No", "MonthlyCharges"].mean()),
            "annualised_revenue_churned": lost * 12}


def _rate(df: pd.DataFrame, mask) -> float:
    sub = df[mask]
    return float(sub[config.TARGET_FLAG].mean()) if len(sub) else float("nan")


def build_insights(df: pd.DataFrame) -> dict:
    """Collect every statistic used in the report and dashboard into one dict."""
    base = kpis(df)
    tables = {c: churn_table(df, c) for c in CATEGORY_COLUMNS if c in df.columns}
    internet = df[df["InternetService"] != "No"]
    drivers = {}
    for col in ("TechSupport", "OnlineSecurity"):
        drivers[col] = {"yes": _rate(internet, internet[col] == "Yes"), "no": _rate(internet, internet[col] == "No")}
    early = df["tenure"] <= 12
    return {
        "kpis": base,
        "revenue": revenue_summary(df),
        "tenure": {
            "avg_tenure_churned": float(df.loc[df[config.TARGET] == "Yes", "tenure"].mean()),
            "avg_tenure_retained": float(df.loc[df[config.TARGET] == "No", "tenure"].mean()),
            "median_tenure_churned": float(df.loc[df[config.TARGET] == "Yes", "tenure"].median()),
            "median_tenure_retained": float(df.loc[df[config.TARGET] == "No", "tenure"].median()),
            "churn_rate_first_12_months": _rate(df, early),
            "churn_rate_after_12_months": _rate(df, ~early),
            "share_of_churners_in_first_12_months": float(early[df[config.TARGET] == "Yes"].mean()),
        },
        "internet_subscribers_support_effect": drivers,
        "autopay": {"autopay_churn_rate": _rate(df, df["PaymentMethod"].str.contains("automatic")),
                    "non_autopay_churn_rate": _rate(df, ~df["PaymentMethod"].str.contains("automatic"))},
        "tables": {c: t.round(4).to_dict(orient="records") for c, t in tables.items()},
        "top_risk_segments": top_risk_segments(df).round(4).to_dict(orient="records"),
        "month_to_month_share_of_churners": float(
            (df.loc[df[config.TARGET] == "Yes", "Contract"] == "Month-to-month").mean()),
    }


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _top(tbl: pd.DataFrame) -> pd.Series:
    return tbl.sort_values("churn_rate", ascending=False).iloc[0]


def _bottom(tbl: pd.DataFrame) -> pd.Series:
    return tbl.sort_values("churn_rate", ascending=True).iloc[0]


def key_findings(df: pd.DataFrame) -> list[str]:
    """Plain-English findings; every figure is computed from ``df``."""
    k, ins = kpis(df), build_insights(df)
    out: list[str] = []
    out.append(f"{k['churned_customers']:,} of {k['total_customers']:,} customers churned - an overall churn rate of "
               f"{_pct(k['churn_rate'])}; {k['retained_customers']:,} customers were retained.")

    t = churn_table(df, "Contract")
    hi, lo = _top(t), _bottom(t)
    out.append(f"Contract type is the strongest single separator: {hi['Contract']} customers churn at {_pct(hi['churn_rate'])} "
               f"versus {_pct(lo['churn_rate'])} for {lo['Contract']} customers. "
               f"{_pct(ins['month_to_month_share_of_churners'], 0)} of all churners were on month-to-month plans.")

    tn = ins["tenure"]
    out.append(f"Churn is concentrated early in the customer lifecycle: the first-12-month churn rate is "
               f"{_pct(tn['churn_rate_first_12_months'])} against {_pct(tn['churn_rate_after_12_months'])} afterwards, and "
               f"{_pct(tn['share_of_churners_in_first_12_months'], 0)} of churners left within their first year. "
               f"Churners had a mean tenure of {tn['avg_tenure_churned']:.1f} months versus {tn['avg_tenure_retained']:.1f} for retained customers.")

    t = churn_table(df, "InternetService")
    hi, lo = _top(t), _bottom(t)
    out.append(f"{hi['InternetService']} internet customers churn at {_pct(hi['churn_rate'])} "
               f"({int(hi['customers']):,} customers), compared with {_pct(lo['churn_rate'])} for '{lo['InternetService']}'.")

    t = churn_table(df, "PaymentMethod")
    hi, lo = _top(t), _bottom(t)
    out.append(f"{hi['PaymentMethod']} payers churn at {_pct(hi['churn_rate'])}, versus {_pct(lo['churn_rate'])} for "
               f"{lo['PaymentMethod']}; automatic-payment customers churn at {_pct(ins['autopay']['autopay_churn_rate'])} "
               f"against {_pct(ins['autopay']['non_autopay_churn_rate'])} for everyone else.")

    sup = ins["internet_subscribers_support_effect"]
    out.append(f"Among internet subscribers, customers WITHOUT tech support churn at {_pct(sup['TechSupport']['no'])} "
               f"vs {_pct(sup['TechSupport']['yes'])} with it; without online security {_pct(sup['OnlineSecurity']['no'])} "
               f"vs {_pct(sup['OnlineSecurity']['yes'])} with it (association, not proof of causation).")

    t = churn_table(df, "SeniorCitizenLabel").set_index("SeniorCitizenLabel")
    out.append(f"Senior citizens churn at {_pct(t.loc['Senior', 'churn_rate'])} compared with "
               f"{_pct(t.loc['Non-Senior', 'churn_rate'])} for non-seniors.")

    t = churn_table(df, "gender").set_index("gender")
    gap = abs(t["churn_rate"].max() - t["churn_rate"].min())
    verdict = "a negligible difference" if gap < 0.02 else "a noticeable difference"
    out.append(f"Gender shows {verdict}: Female {_pct(t.loc['Female', 'churn_rate'])} vs Male {_pct(t.loc['Male', 'churn_rate'])}.")

    t = churn_table(df, "MonthlyChargesBand")
    hi = _top(t)
    out.append(f"Churn is highest in the '{hi['MonthlyChargesBand']}' monthly-charge band ({_pct(hi['churn_rate'])}); "
               f"churners pay on average ${ins['revenue']['avg_monthly_charges_churned']:.2f}/month vs "
               f"${ins['revenue']['avg_monthly_charges_retained']:.2f} for retained customers.")

    r = ins["revenue"]
    out.append(f"Churned customers represent ${r['monthly_revenue_churned']:,.0f} of ${r['monthly_revenue_total']:,.0f} monthly "
               f"recurring revenue ({_pct(r['share_of_monthly_revenue_churned'])}), roughly ${r['annualised_revenue_churned']:,.0f} per year.")

    seg = top_risk_segments(df, min_customers=100, top=1).iloc[0]
    out.append(f"Highest-risk segment (min. 100 customers): {seg['Contract']} + {seg['InternetService']} internet + "
               f"{seg['PaymentMethod']} - {_pct(seg['churn_rate'])} churn across {int(seg['customers']):,} customers.")
    return out


def recommendations(df: pd.DataFrame) -> list[dict]:
    """Prioritised, data-backed retention recommendations (numbers computed from ``df``)."""
    ins = build_insights(df)
    ct = churn_table(df, "Contract").set_index("Contract")
    pm = churn_table(df, "PaymentMethod")
    pm_top = _top(pm)
    inet = churn_table(df, "InternetService")
    inet_top = _top(inet)
    tn = ins["tenure"]
    sup = ins["internet_subscribers_support_effect"]
    seg = churn_table(df, "CustomerSegment").sort_values("churn_rate", ascending=False).iloc[0]
    r = ins["revenue"]
    return [
        {"priority": "High", "title": "Convert month-to-month customers to longer contracts",
         "evidence": f"Month-to-month churn is {_pct(ct.loc['Month-to-month', 'churn_rate'])} vs "
                     f"{_pct(ct.loc['One year', 'churn_rate'])} (one-year) and {_pct(ct.loc['Two year', 'churn_rate'])} (two-year).",
         "action": "Offer loyalty pricing, a free add-on or a bill credit for moving to a 12/24-month term; trigger the offer "
                   "around months 3-6 when the switching decision is still open."},
        {"priority": "High", "title": "Build a first-year onboarding and early-warning programme",
         "evidence": f"{_pct(tn['share_of_churners_in_first_12_months'], 0)} of churners leave in year one "
                     f"(first-year churn {_pct(tn['churn_rate_first_12_months'])}).",
         "action": "Run welcome calls, a 30/60/90-day check-in and proactive service-quality checks; route customers scored "
                   "'High' by the churn model to a retention team."},
        {"priority": "High", "title": f"Investigate service quality and pricing for {inet_top['InternetService']} internet",
         "evidence": f"{inet_top['InternetService']} customers churn at {_pct(inet_top['churn_rate'])} "
                     f"({int(inet_top['customers']):,} customers).",
         "action": "Run a root-cause review (outages, speed vs. promise, competitor offers) and test price-lock or speed-guarantee "
                   "offers on this base."},
        {"priority": "Medium", "title": "Bundle tech support and online security",
         "evidence": f"Internet subscribers without tech support churn at {_pct(sup['TechSupport']['no'])} vs "
                     f"{_pct(sup['TechSupport']['yes'])} with it.",
         "action": "Offer a free 3-6 month trial of support/security to at-risk subscribers and measure the retention lift with an A/B test "
                   "(the data shows association, so validate causality before scaling)."},
        {"priority": "Medium", "title": f"Migrate {pm_top['PaymentMethod']} customers to automatic payment",
         "evidence": f"{pm_top['PaymentMethod']} churn is {_pct(pm_top['churn_rate'])}; automatic-payment customers churn at "
                     f"{_pct(ins['autopay']['autopay_churn_rate'])}.",
         "action": "Offer a small one-off incentive for enrolling in auto-pay and simplify the enrolment journey."},
        {"priority": "Medium", "title": f"Prioritise the '{seg['CustomerSegment']}' segment",
         "evidence": f"This segment has {_pct(seg['churn_rate'])} churn across {int(seg['customers']):,} customers.",
         "action": "Use it as the first target list for retention campaigns, then refine with the model's churn probability."},
        {"priority": "Ongoing", "title": "Operationalise the churn model",
         "evidence": f"Churned customers carry about ${r['monthly_revenue_churned']:,.0f} of monthly recurring revenue.",
         "action": "Score customers monthly, review the High-risk list weekly, track campaign uplift against a control group and "
                   "retrain the model on a schedule."},
    ]


if __name__ == "__main__":
    from src import data_cleaning
    frame = data_cleaning.load_clean()
    for line in key_findings(frame):
        print("-", line)
