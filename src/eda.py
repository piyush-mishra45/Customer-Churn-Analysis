"""Exploratory data analysis: generates every chart into outputs/figures/ and a JSON summary.

Usage:  python src/eda.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src import data_cleaning, insights
from src.plot_style import CHURN_PALETTE, apply_theme, save_fig

logger = logging.getLogger(__name__)

# (column, figure name, title, optional category order)
BREAKDOWNS = [
    ("gender", "03_churn_by_gender.png", "Churn by gender", None),
    ("SeniorCitizenLabel", "04_churn_by_senior_citizen.png", "Churn by senior-citizen status", None),
    ("Contract", "05_churn_by_contract.png", "Churn by contract type", ["Month-to-month", "One year", "Two year"]),
    ("PaymentMethod", "06_churn_by_payment_method.png", "Churn by payment method", None),
    ("InternetService", "07_churn_by_internet_service.png", "Churn by internet service", ["DSL", "Fiber optic", "No"]),
    ("TenureGroup", "08_churn_by_tenure_group.png", "Churn by tenure group", config.TENURE_LABELS),
    ("MonthlyChargesBand", "09_churn_by_monthly_charges_band.png", "Churn by monthly-charges band", config.CHARGE_LABELS),
    ("Partner", "12_churn_by_partner.png", "Churn by partner status", ["No", "Yes"]),
    ("Dependents", "13_churn_by_dependents.png", "Churn by dependents", ["No", "Yes"]),
    ("OnlineSecurity", "14_churn_by_online_security.png", "Churn by online security", ["No", "Yes", "No internet service"]),
    ("TechSupport", "15_churn_by_tech_support.png", "Churn by tech support", ["No", "Yes", "No internet service"]),
]


def _wrap(label: str, width: int = 14) -> str:
    """Wrap long category labels onto two lines."""
    if len(label) <= width:
        return label
    parts, line = [], ""
    for word in label.split():
        if len(line) + len(word) + 1 > width and line:
            parts.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    parts.append(line)
    return "\n".join(parts)


def breakdown_chart(df: pd.DataFrame, col: str, title: str, order: list[str] | None, fname: str) -> Path:
    """Two-panel chart: stacked customer counts (left) and churn rate with overall line (right)."""
    tbl = insights.churn_table(df, col, order)
    overall = df[config.TARGET_FLAG].mean()
    labels = [_wrap(str(v)) for v in tbl[col]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(tbl))
    axes[0].bar(x, tbl["retained"], color=config.COLOR_RETAINED, label="Retained")
    axes[0].bar(x, tbl["churned"], bottom=tbl["retained"], color=config.COLOR_CHURN, label="Churned")
    for i, r in tbl.iterrows():
        axes[0].text(i, r["customers"] * 1.01, f"{int(r['customers']):,}", ha="center", fontsize=9)
    axes[0].set_xticks(x, labels)
    axes[0].set(ylabel="Customers", title="Customers (retained vs churned)")
    axes[0].legend()
    bars = axes[1].bar(x, tbl["churn_rate"] * 100, color=config.COLOR_CYAN)
    for b, rate in zip(bars, tbl["churn_rate"]):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{rate:.1%}", ha="center",
                     fontsize=10, fontweight="bold", color=config.COLOR_NAVY)
    axes[1].axhline(overall * 100, ls="--", color=config.COLOR_CHURN, lw=1.5, label=f"Overall {overall:.1%}")
    axes[1].set_xticks(x, labels)
    axes[1].set(ylabel="Churn rate (%)", ylim=(0, max(tbl["churn_rate"].max() * 100 * 1.2, overall * 130)),
                title="Churn rate")
    axes[1].legend()
    fig.suptitle(title, fontsize=15, fontweight="bold", color=config.COLOR_NAVY, y=1.02)
    return save_fig(fig, fname)


def run(clean_path: Path | str | None = None, fig_dir: Path | str | None = None) -> dict:
    """Generate all EDA figures and write ``outputs/eda_summary.json``."""
    config.ensure_directories()
    apply_theme()
    fig_dir = Path(fig_dir) if fig_dir else config.FIGURES_DIR
    df = data_cleaning.load_clean(clean_path)
    k = insights.kpis(df)
    made: list[str] = []

    # 01 - overall churn distribution (pie + bar)
    counts = df[config.TARGET].value_counts().reindex(["No", "Yes"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].pie(counts, labels=["Retained", "Churned"], autopct=lambda p: f"{p:.1f}%", startangle=90,
                colors=[config.COLOR_RETAINED, config.COLOR_CHURN], wedgeprops=dict(width=0.42, edgecolor="white"),
                textprops=dict(fontsize=11))
    axes[0].set_title("Churned vs retained customers")
    bars = axes[1].bar(["Retained", "Churned"], counts.values, color=[config.COLOR_RETAINED, config.COLOR_CHURN])
    for b, v in zip(bars, counts.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}", ha="center", fontweight="bold")
    axes[1].set(ylabel="Customers", title="Customer counts")
    made.append(save_fig(fig, "01_churn_distribution.png", fig_dir).name)

    # 02 - overall customer distribution (profile of the base)
    profile = ["gender", "SeniorCitizenLabel", "Partner", "Dependents", "Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, col in zip(axes.ravel(), profile):
        vc = df[col].value_counts()
        ax.bar([_wrap(str(i), 12) for i in vc.index], vc.values, color=config.COLOR_BLUE)
        for i, v in enumerate(vc.values):
            ax.text(i, v, f"{v / len(df):.0%}", ha="center", va="bottom", fontsize=9)
        ax.set_title(col, fontsize=11)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Overall customer distribution", fontsize=15, fontweight="bold", color=config.COLOR_NAVY)
    fig.tight_layout()
    made.append(save_fig(fig, "02_customer_distribution.png", fig_dir).name)

    # 03.. - churn breakdowns for every requested dimension
    for col, fname, title, order in BREAKDOWNS:
        made.append(breakdown_chart(df, col, title, order, fname).name)

    # 10 - churn vs MonthlyCharges (histogram, KDE, box), 11 - TotalCharges, 08b - tenure
    for col, fname, title in (("tenure", "08b_tenure_distribution.png", "Tenure (months)"),
                              ("MonthlyCharges", "10_churn_by_monthly_charges.png", "Monthly charges ($)"),
                              ("TotalCharges", "11_churn_by_total_charges.png", "Total charges ($)")):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        sns.histplot(data=df, x=col, hue=config.TARGET, palette=CHURN_PALETTE, bins=30, multiple="layer",
                     alpha=0.6, ax=axes[0])
        axes[0].set_title(f"{title}: histogram")
        sns.kdeplot(data=df, x=col, hue=config.TARGET, palette=CHURN_PALETTE, fill=True, common_norm=False,
                    alpha=0.35, ax=axes[1], warn_singular=False)
        axes[1].set_title(f"{title}: density")
        sns.boxplot(data=df, x=config.TARGET, y=col, hue=config.TARGET, palette=CHURN_PALETTE, legend=False,
                    order=["No", "Yes"], ax=axes[2])
        axes[2].set_xticks([0, 1], ["Retained", "Churned"])
        axes[2].set_title(f"{title}: box plot")
        axes[2].set_xlabel("")
        made.append(save_fig(fig, fname, fig_dir).name)

    # 16 - combined box plots
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, col in zip(axes, ("tenure", "MonthlyCharges", "TotalCharges")):
        sns.boxplot(data=df, x=config.TARGET, y=col, hue=config.TARGET, palette=CHURN_PALETTE, legend=False,
                    order=["No", "Yes"], ax=ax)
        ax.set_xticks([0, 1], ["Retained", "Churned"])
        ax.set_xlabel("")
        ax.set_title(col)
    fig.suptitle("Numeric features by churn status", fontsize=14, fontweight="bold", color=config.COLOR_NAVY)
    made.append(save_fig(fig, "16_boxplots_numeric_by_churn.png", fig_dir).name)

    # 17 - churn rate by 10 equal-width tenure bins and $10 monthly-charge bins (line view)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    tb = pd.cut(df["tenure"], bins=range(-1, 73, 6)).astype(str)
    mb = pd.cut(df["MonthlyCharges"], bins=range(10, 130, 10))
    for ax, key, name in ((axes[0], tb, "Tenure (6-month bins)"), (axes[1], mb, "Monthly charges ($10 bins)")):
        rate = df.groupby(key, observed=True)[config.TARGET_FLAG].mean() * 100
        ax.plot(range(len(rate)), rate.values, marker="o", color=config.COLOR_BLUE, lw=2.2)
        ax.fill_between(range(len(rate)), rate.values, alpha=0.15, color=config.COLOR_CYAN)
        ax.set_xticks(range(len(rate)), [str(i).replace("(", "").replace("]", "").replace(", ", "-") for i in rate.index],
                      rotation=45, fontsize=8)
        ax.set(ylabel="Churn rate (%)", title=f"Churn rate by {name}")
    made.append(save_fig(fig, "17_churn_rate_continuous_bins.png", fig_dir).name)

    # 18 - correlation heatmap of numeric features + churn, and 19 - correlation with churn
    encoded = pd.read_csv(config.ENCODED_DATA_PATH if clean_path is None else Path(clean_path).with_name(config.ENCODED_DATA_PATH.name))
    num = encoded.drop(columns=[config.ID_COL])
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", config.TARGET_FLAG]].corr(),
                annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation heatmap - numeric features")
    made.append(save_fig(fig, "18_correlation_heatmap_numeric.png", fig_dir).name)

    corr = num.corr()[config.TARGET_FLAG].drop(config.TARGET_FLAG).sort_values()
    sel = pd.concat([corr.head(10), corr.tail(10)])
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(sel.index, sel.values, color=[config.COLOR_CHURN if v > 0 else config.COLOR_BLUE for v in sel])
    ax.axvline(0, color=config.COLOR_NAVY, lw=1)
    ax.set(xlabel="Correlation with churn", title="Features most correlated with churn (encoded data)")
    made.append(save_fig(fig, "19_correlation_with_churn.png", fig_dir).name)

    # 20 - full encoded-feature heatmap (top 18 by |correlation|)
    top_cols = corr.abs().sort_values(ascending=False).head(18).index.tolist() + [config.TARGET_FLAG]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(num[top_cols].corr(), cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7},
                ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation heatmap - top 18 encoded features vs churn")
    made.append(save_fig(fig, "20_correlation_heatmap_encoded.png", fig_dir).name)

    # 21 - business insight: churn rate heatmap contract x tenure group; contract x internet
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, (row, colname, order_r, order_c, ttl) in zip(axes, (
            ("Contract", "TenureGroup", ["Month-to-month", "One year", "Two year"], config.TENURE_LABELS, "Contract x tenure group"),
            ("Contract", "InternetService", ["Month-to-month", "One year", "Two year"], ["DSL", "Fiber optic", "No"], "Contract x internet service"))):
        pivot = df.pivot_table(index=row, columns=colname, values=config.TARGET_FLAG, aggfunc="mean").reindex(index=order_r, columns=order_c)
        sns.heatmap(pivot * 100, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Churn rate (%)"})
        ax.set_title(f"Churn rate (%) - {ttl}")
        ax.set_xlabel("")
        ax.set_ylabel("")
    made.append(save_fig(fig, "21_insight_churn_heatmaps.png", fig_dir).name)

    # 22 - business insight: customer segments + monthly revenue at risk by contract
    seg = insights.churn_table(df, "CustomerSegment", config.CUSTOMER_SEGMENTS)
    rev = df.groupby("Contract").apply(lambda g: pd.Series({
        "retained": g.loc[g[config.TARGET] == "No", "MonthlyCharges"].sum(),
        "churned": g.loc[g[config.TARGET] == "Yes", "MonthlyCharges"].sum()}), include_groups=False
    ).reindex(["Month-to-month", "One year", "Two year"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    bars = axes[0].barh([_wrap(s, 28) for s in seg["CustomerSegment"]][::-1], seg["churn_rate"].values[::-1] * 100, color=config.COLOR_BLUE)
    for b, (rate, n) in zip(bars, zip(seg["churn_rate"].values[::-1], seg["customers"].values[::-1])):
        axes[0].text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{rate:.1%} (n={int(n):,})", va="center", fontsize=9)
    axes[0].set(xlabel="Churn rate (%)", xlim=(0, seg["churn_rate"].max() * 100 * 1.35), title="Customer segments: churn rate")
    axes[1].bar(rev.index, rev["retained"], color=config.COLOR_RETAINED, label="Retained customers")
    axes[1].bar(rev.index, rev["churned"], bottom=rev["retained"], color=config.COLOR_CHURN, label="Churned customers")
    axes[1].set(ylabel="Monthly recurring revenue ($)", title="Monthly revenue by contract (incl. churned)")
    axes[1].legend()
    made.append(save_fig(fig, "22_insight_segments_and_revenue.png", fig_dir).name)

    # 23 - business insight: top-10 highest-risk segments
    top = insights.top_risk_segments(df, min_customers=100, top=8)
    labels = [f"{r.Contract} | {r.InternetService} | {r.PaymentMethod}" for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.barh(labels[::-1], top["churn_rate"].values[::-1] * 100, color=config.COLOR_CHURN)
    for i, (rate, n) in enumerate(zip(top["churn_rate"].values[::-1], top["customers"].values[::-1])):
        ax.text(rate * 100 + 0.6, i, f"{rate:.1%} (n={int(n):,})", va="center", fontsize=9)
    ax.set(xlabel="Churn rate (%)", xlim=(0, top["churn_rate"].max() * 100 * 1.25),
           title="Highest-risk customer segments (min. 100 customers)")
    made.append(save_fig(fig, "23_insight_high_risk_segments.png", fig_dir).name)

    # 24 - business insight: churn vs number of protection services (internet subscribers)
    inet = df[df["InternetService"] != "No"].copy()
    inet["NumProtection"] = (inet[config.PROTECTION_SERVICES] == "Yes").sum(axis=1)
    rate = inet.groupby("NumProtection")[config.TARGET_FLAG].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar(rate.index.astype(str), rate["mean"] * 100, color=config.COLOR_CYAN)
    for b, (m, n) in zip(bars, zip(rate["mean"], rate["size"])):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{m:.1%}\nn={n:,}", ha="center", fontsize=9)
    ax.set(xlabel="Number of protection services (security, backup, device protection, tech support)",
           ylabel="Churn rate (%)", ylim=(0, rate["mean"].max() * 100 * 1.25),
           title="Internet subscribers: churn falls as protection services increase")
    made.append(save_fig(fig, "24_insight_protection_services.png", fig_dir).name)

    summary = insights.build_insights(df)
    summary["figures"] = made
    config.EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8") \
        if fig_dir == config.FIGURES_DIR else None
    logger.info("EDA complete: %d figures saved to %s | overall churn %.1f%%", len(made), fig_dir, 100 * k["churn_rate"])
    return summary


if __name__ == "__main__":
    config.setup_logging()
    try:
        run()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
