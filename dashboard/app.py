"""Customer Churn Streamlit application.

Run from the project root:   streamlit run dashboard/app.py

Pages: Home Dashboard | Customer Overview | Churn Analysis | Customer Segmentation |
       Churn Prediction | Business Insights
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import config
from src import data_cleaning, insights, predict_churn
from src.plot_style import CHURN_PALETTE, apply_theme

apply_theme()
st.set_page_config(page_title="Customer Churn Analytics", page_icon=":bar_chart:", layout="wide")

CSS = f"""
<style>
.kpi {{background:#FFFFFF;border:1px solid #DCE6F2;border-left:5px solid {config.COLOR_BLUE};border-radius:10px;
       padding:14px 16px;box-shadow:0 1px 3px rgba(11,31,58,.06);}}
.kpi.alert {{border-left-color:{config.COLOR_CHURN};}}
.kpi .label {{color:#5B6B82;font-size:.78rem;text-transform:uppercase;letter-spacing:.04em;}}
.kpi .value {{color:{config.COLOR_NAVY};font-size:1.7rem;font-weight:700;line-height:1.2;}}
.hero {{background:linear-gradient(90deg,{config.COLOR_NAVY},{config.COLOR_BLUE});color:#fff;padding:18px 24px;border-radius:12px;margin-bottom:14px;}}
.hero h1 {{margin:0;font-size:1.6rem;color:#fff;}} .hero p {{margin:2px 0 0;color:#CFE7FF;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- data loading
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = data_cleaning.load_clean()
    if config.RISK_SCORES_PATH.exists():
        scores = pd.read_csv(config.RISK_SCORES_PATH, dtype={config.ID_COL: str})
        df = df.merge(scores[[config.ID_COL, "ChurnProbability", "RiskLevel"]], on=config.ID_COL, how="left")
    return df


@st.cache_resource(show_spinner=False)
def load_model():
    try:
        return predict_churn.load_model()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def kpi_card(label: str, value: str, alert: bool = False) -> None:
    st.markdown(f'<div class="kpi {"alert" if alert else ""}"><div class="label">{label}</div><div class="value">{value}</div></div>',
                unsafe_allow_html=True)


def kpi_row(df: pd.DataFrame) -> None:
    k = insights.kpis(df)
    cols = st.columns(6)
    items = [("Total customers", f"{k['total_customers']:,}", False), ("Churned", f"{k['churned_customers']:,}", True),
             ("Retained", f"{k['retained_customers']:,}", False), ("Churn rate", f"{k['churn_rate']:.1%}", True),
             ("Avg monthly charges", f"${k['avg_monthly_charges']:.2f}", False), ("Avg tenure", f"{k['avg_tenure']:.1f} mo", False)]
    for col, (label, value, alert) in zip(cols, items):
        with col:
            kpi_card(label, value, alert)


def churn_rate_chart(df: pd.DataFrame, col: str, order: list[str] | None = None):
    tbl = insights.churn_table(df, col, order)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(tbl[col].astype(str), tbl["churn_rate"] * 100, color=config.COLOR_CYAN)
    for b, (rate, n) in zip(bars, zip(tbl["churn_rate"], tbl["customers"])):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{rate:.1%}\nn={int(n):,}", ha="center", fontsize=8)
    ax.axhline(df[config.TARGET_FLAG].mean() * 100, ls="--", color=config.COLOR_CHURN, lw=1.2)
    ax.set(ylabel="Churn rate (%)", ylim=(0, max(tbl["churn_rate"].max() * 125, 5)), title=f"Churn rate by {col}")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    return fig


def show(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# -------------------------------------------------------------------- sidebar
df_all = load_data()
st.sidebar.title("Customer Churn")
page = st.sidebar.radio("Navigate", ["Home Dashboard", "Customer Overview", "Churn Analysis", "Customer Segmentation",
                                     "Churn Prediction", "Business Insights"])
st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
sel_gender = st.sidebar.multiselect("Gender", sorted(df_all["gender"].unique()), default=sorted(df_all["gender"].unique()))
sel_contract = st.sidebar.multiselect("Contract", sorted(df_all["Contract"].unique()), default=sorted(df_all["Contract"].unique()))
sel_internet = st.sidebar.multiselect("Internet service", sorted(df_all["InternetService"].unique()), default=sorted(df_all["InternetService"].unique()))
sel_pay = st.sidebar.multiselect("Payment method", sorted(df_all["PaymentMethod"].unique()), default=sorted(df_all["PaymentMethod"].unique()))
sel_senior = st.sidebar.multiselect("Senior citizen", sorted(df_all["SeniorCitizenLabel"].unique()), default=sorted(df_all["SeniorCitizenLabel"].unique()))
tmin, tmax = int(df_all["tenure"].min()), int(df_all["tenure"].max())
sel_tenure = st.sidebar.slider("Tenure (months)", tmin, tmax, (tmin, tmax))

df = df_all[df_all["gender"].isin(sel_gender) & df_all["Contract"].isin(sel_contract)
            & df_all["InternetService"].isin(sel_internet) & df_all["PaymentMethod"].isin(sel_pay)
            & df_all["SeniorCitizenLabel"].isin(sel_senior) & df_all["tenure"].between(*sel_tenure)]
st.sidebar.caption(f"{len(df):,} of {len(df_all):,} customers selected")

st.markdown(f'<div class="hero"><h1>{page}</h1><p>IBM Telco customer base - churn analytics and prediction</p></div>', unsafe_allow_html=True)
if df.empty:
    st.warning("No customers match the current filters. Widen the filters in the sidebar.")
    st.stop()

# ------------------------------------------------------------------ pages
if page == "Home Dashboard":
    kpi_row(df)
    st.markdown("")
    c1, c2, c3 = st.columns(3)
    with c1:
        counts = df[config.TARGET].value_counts().reindex(["No", "Yes"]).fillna(0)
        fig, ax = plt.subplots(figsize=(5, 3.8))
        ax.pie(counts, labels=["Retained", "Churned"], autopct="%1.1f%%", startangle=90,
               colors=[config.COLOR_RETAINED, config.COLOR_CHURN], wedgeprops=dict(width=0.42, edgecolor="white"))
        ax.set_title("Churned vs retained")
        show(fig)
    with c2:
        show(churn_rate_chart(df, "Contract", ["Month-to-month", "One year", "Two year"]))
    with c3:
        show(churn_rate_chart(df, "TenureGroup", config.TENURE_LABELS))
    c4, c5, c6 = st.columns(3)
    with c4:
        show(churn_rate_chart(df, "InternetService", ["DSL", "Fiber optic", "No"]))
    with c5:
        show(churn_rate_chart(df, "PaymentMethod"))
    with c6:
        show(churn_rate_chart(df, "MonthlyChargesBand", config.CHARGE_LABELS))

elif page == "Customer Overview":
    kpi_row(df)
    st.subheader("Customer search")
    query = st.text_input("Enter a customerID (e.g. 7590-VHVEG)").strip()
    if query:
        match = df_all[df_all[config.ID_COL].str.upper() == query.upper()]
        if match.empty:
            st.error(f"No customer with ID '{query}'.")
        else:
            row = match.iloc[0]
            st.success(f"Customer {row[config.ID_COL]} - actual status: {'Churned' if row['Churn'] == 'Yes' else 'Retained'}")
            st.dataframe(match.T.rename(columns={match.index[0]: "value"}))
            if "ChurnProbability" in match.columns and pd.notna(row.get("ChurnProbability")):
                st.info(f"Out-of-sample model risk: **{row['RiskLevel']}** (churn probability {row['ChurnProbability']:.1%})")
    st.subheader("Customer profile")
    dim = st.selectbox("Distribution of", ["gender", "SeniorCitizenLabel", "Partner", "Dependents", "Contract", "InternetService",
                                            "PaymentMethod", "PaperlessBilling", "TenureGroup", "MonthlyChargesBand"])
    c1, c2 = st.columns(2)
    with c1:
        vc = df[dim].value_counts()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar(vc.index.astype(str), vc.values, color=config.COLOR_BLUE)
        ax.set(ylabel="Customers", title=f"Customers by {dim}")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
        show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.histplot(df, x="MonthlyCharges", hue=config.TARGET, palette=CHURN_PALETTE, bins=30, multiple="layer", alpha=0.6, ax=ax)
        ax.set_title("Monthly charges by churn status")
        show(fig)
    st.subheader("Customer table")
    cols = [config.ID_COL, "gender", "SeniorCitizenLabel", "tenure", "Contract", "InternetService", "PaymentMethod",
            "MonthlyCharges", "TotalCharges", "Churn"] + [c for c in ("ChurnProbability", "RiskLevel") if c in df.columns]
    st.dataframe(df[cols], height=320)
    st.download_button("Download filtered customers (CSV)", df[cols].to_csv(index=False).encode("utf-8"), "filtered_customers.csv", "text/csv")

elif page == "Churn Analysis":
    kpi_row(df)
    dims = {"Contract": ["Month-to-month", "One year", "Two year"], "PaymentMethod": None, "InternetService": ["DSL", "Fiber optic", "No"],
            "gender": None, "SeniorCitizenLabel": None, "Partner": None, "Dependents": None, "OnlineSecurity": None,
            "TechSupport": None, "PaperlessBilling": None, "TenureGroup": config.TENURE_LABELS, "MonthlyChargesBand": config.CHARGE_LABELS}
    dim = st.selectbox("Analyse churn by", list(dims))
    c1, c2 = st.columns([3, 2])
    with c1:
        show(churn_rate_chart(df, dim, dims[dim]))
    with c2:
        st.dataframe(insights.churn_table(df, dim, dims[dim])[[dim, "customers", "churned", "churn_rate"]]
                     .style.format({"churn_rate": "{:.1%}"}))
    st.subheader("Numeric drivers")
    num = st.selectbox("Numeric feature", ["tenure", "MonthlyCharges", "TotalCharges"])
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.histplot(df, x=num, hue=config.TARGET, palette=CHURN_PALETTE, bins=30, multiple="layer", alpha=0.6, ax=ax)
        show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.boxplot(df, x=config.TARGET, y=num, hue=config.TARGET, palette=CHURN_PALETTE, legend=False, order=["No", "Yes"], ax=ax)
        show(fig)
    st.subheader("Two-way churn heatmap")
    a, b = st.columns(2)
    row_dim = a.selectbox("Rows", ["Contract", "InternetService", "PaymentMethod", "TenureGroup"], index=0)
    col_dim = b.selectbox("Columns", ["TenureGroup", "InternetService", "PaymentMethod", "Contract"], index=1)
    if row_dim == col_dim:
        st.info("Pick two different dimensions.")
    else:
        pivot = df.pivot_table(index=row_dim, columns=col_dim, values=config.TARGET_FLAG, aggfunc="mean") * 100
        fig, ax = plt.subplots(figsize=(9, 3.8))
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Churn rate (%)"})
        show(fig)

elif page == "Customer Segmentation":
    kpi_row(df)
    seg = insights.churn_table(df, "CustomerSegment", config.CUSTOMER_SEGMENTS)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.barh(seg["CustomerSegment"][::-1], seg["churn_rate"][::-1] * 100, color=config.COLOR_BLUE)
        ax.set(xlabel="Churn rate (%)", title="Churn rate by segment")
        show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.scatter(seg["customers"], seg["churn_rate"] * 100, s=seg["avg_monthly_charges"] * 6, color=config.COLOR_CYAN, edgecolor=config.COLOR_NAVY)
        for r in seg.itertuples():
            ax.annotate(r.CustomerSegment[:2], (r.customers, r.churn_rate * 100), ha="center", va="center", fontsize=9, fontweight="bold")
        ax.set(xlabel="Customers", ylabel="Churn rate (%)", title="Segment size vs churn (bubble = avg monthly charge)")
        show(fig)
    st.dataframe(seg[["CustomerSegment", "customers", "churned", "churn_rate", "avg_monthly_charges"]]
                 .style.format({"churn_rate": "{:.1%}", "avg_monthly_charges": "${:.2f}"}))
    st.subheader("Highest-risk customer groups")
    min_n = st.slider("Minimum customers per group", 20, 300, 50, step=10)
    top = insights.top_risk_segments(df, min_customers=min_n, top=10)
    st.dataframe(top.style.format({"churn_rate": "{:.1%}"}))
    if "RiskLevel" in df.columns:
        st.subheader("Model risk tiers (out-of-sample scores)")
        tiers = (df.groupby("RiskLevel")[config.TARGET_FLAG].agg(customers="size", churn_rate="mean")
                 .reindex(["Low", "Medium", "High"]).dropna())
        st.dataframe(tiers.style.format({"churn_rate": "{:.1%}"}))

elif page == "Churn Prediction":
    bundle = load_model()
    if bundle is None:
        st.error("No trained model found. Run `python main.py --step train` first.")
        st.stop()
    st.caption(f"Model: **{bundle['model_name']}** | decision threshold {bundle['threshold']:.2f} | "
               "scores rank customers by risk (class-weighted, so not calibrated probabilities).")
    tab1, tab2 = st.tabs(["Single customer", "Batch (CSV upload)"])
    with tab1:
        cat = lambda c: sorted(df_all[c].unique())  # noqa: E731
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", cat("gender"))
        senior = c1.selectbox("Senior citizen", ["No", "Yes"])
        partner = c1.selectbox("Partner", ["No", "Yes"])
        dependents = c1.selectbox("Dependents", ["No", "Yes"])
        tenure = c2.slider("Tenure (months)", 0, 72, 12)
        contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = c2.selectbox("Paperless billing", ["Yes", "No"])
        payment = c2.selectbox("Payment method", cat("PaymentMethod"))
        monthly = c3.number_input("Monthly charges ($)", 15.0, 130.0, 70.0, step=0.5)
        auto_total = c3.checkbox("Estimate total charges (tenure x monthly)", value=True)
        total = c3.number_input("Total charges ($)", 0.0, 10000.0, float(round(tenure * monthly, 2)), disabled=auto_total)
        if auto_total:
            total = round(tenure * monthly, 2)
        phone = c1.selectbox("Phone service", ["Yes", "No"])
        lines = "No phone service" if phone == "No" else c1.selectbox("Multiple lines", ["No", "Yes"])
        internet = c2.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=1)
        addons = {}
        for name in config.ADDON_SERVICES:
            addons[name] = "No internet service" if internet == "No" else c3.selectbox(name, ["No", "Yes"])
        if st.button("Predict churn risk", type="primary"):
            record = {"gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner, "Dependents": dependents,
                      "tenure": tenure, "PhoneService": phone, "MultipleLines": lines, "InternetService": internet, **addons,
                      "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
                      "MonthlyCharges": float(monthly), "TotalCharges": float(total)}
            res = predict_churn.predict_single(record, bundle)
            colour = {"High": config.COLOR_CHURN, "Medium": "#F5A623", "Low": config.COLOR_CYAN}[res["risk_level"]]
            st.markdown(f"<div class='kpi' style='border-left-color:{colour}'><div class='label'>Predicted risk</div>"
                        f"<div class='value' style='color:{colour}'>{res['risk_level']} risk - score {res['churn_probability']:.1%}</div></div>",
                        unsafe_allow_html=True)
            st.write(f"Predicted outcome at threshold {bundle['threshold']:.2f}: **{'Likely to churn' if res['predicted_churn'] == 'Yes' else 'Likely to stay'}**")
    with tab2:
        st.write("Upload a CSV in the Telco format (the 19 feature columns; `customerID` and `Churn` optional).")
        sample = config.SAMPLE_DIR / "sample_customers_for_upload.csv"
        if sample.exists():
            st.download_button("Download a sample file", sample.read_bytes(), sample.name, "text/csv")
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            try:
                scored = predict_churn.predict_dataframe(pd.read_csv(up, dtype={config.ID_COL: str}), bundle)
            except Exception as exc:  # show a friendly message instead of a stack trace
                st.error(f"Could not score this file: {exc}")
            else:
                st.success(f"Scored {len(scored):,} customers")
                st.dataframe(scored, height=320)
                st.bar_chart(scored["RiskLevel"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0))
                buf = io.StringIO()
                scored.to_csv(buf, index=False)
                st.download_button("Download predictions (CSV)", buf.getvalue().encode("utf-8"), "churn_predictions.csv", "text/csv")

elif page == "Business Insights":
    st.caption("Insights use the full dataset (filters do not apply here).")
    st.subheader("Key findings")
    for finding in insights.key_findings(df_all):
        st.markdown(f"- {finding}")
    st.subheader("Recommendations")
    for rec in insights.recommendations(df_all):
        with st.expander(f"[{rec['priority']}] {rec['title']}"):
            st.write(f"**Evidence:** {rec['evidence']}")
            st.write(f"**Action:** {rec['action']}")
    ev = load_json(str(config.MODEL_EVALUATION_PATH))
    if ev:
        m = ev["selected_metrics_tuned_threshold"]
        st.subheader(f"Model: {ev['selected_model']}")
        cols = st.columns(5)
        for col, (label, key) in zip(cols, [("ROC-AUC", "roc_auc"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("Accuracy", "accuracy")]):
            col.metric(label, f"{m[key]:.3f}")
        fig_path = config.FIGURES_DIR / "feature_importance.png"
        if fig_path.exists():
            st.image(str(fig_path), caption="Permutation feature importance (test set)")
