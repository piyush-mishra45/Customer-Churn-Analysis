# Customer Churn Analysis & Prediction

End-to-end churn project on the **IBM Telco Customer Churn** dataset: data cleaning, EDA, SQL analysis, machine-learning
prediction, a Power BI build kit, a Streamlit app and an automatically generated PDF report. Every number in this README
and in the reports is computed from the dataset by the code in this repository.

## Project Objectives

* Calculate the churn rate and analyse retention
* Identify the factors associated with churn and the highest-risk customer segments
* Predict which customers are likely to leave (machine learning)
* Turn the findings into actionable retention recommendations

## Technologies Used

Python 3, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SQL (SQLite default / MySQL 8), Power BI + DAX, ReportLab, Streamlit, CSV.

## Dataset Information

7,043 customers x 21 columns (demographics, account, services, `Churn`). Source:
<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>. The CSV is included in `data/raw/`.
See `data/README.md` (download/placement, validation) and `data/data_dictionary.md`.

## Folder Structure

```
Customer-Churn-Analysis/
|-- data/            raw/  processed/  sample/  README.md  data_dictionary.md
|-- notebooks/       customer_churn_eda.ipynb          (executed, outputs included)
|-- src/             data_cleaning.py  features.py  eda.py  insights.py  database.py
|                    train_model.py  predict_churn.py  model_evaluation.py
|                    powerbi_export.py  report_generator.py  plot_style.py
|-- sql/             schema.sql  schema_sqlite.sql  churn_analysis.sql  import_instructions.md
|-- powerbi/         dax_measures.md  dashboard_design.md  power_query.m  theme/churn_theme.json  data/customer_churn.csv
|-- models/          churn_model.joblib  candidate_models.joblib  model_metadata.json
|-- outputs/         figures/ (33 charts)  predictions/  sql_results/  model_comparison.csv  cv_results.csv ...
|-- reports/         Customer_Churn_Analysis_Report.pdf  business_insights.md
|-- dashboard/       app.py                            (+ .streamlit/config.toml at project root)
|-- tests/           test_pipeline.py                  (37 tests)
|-- config.py  main.py  requirements.txt  run_project.bat  .gitignore  README.md
```

## Installation (Windows 11)

Requires Python 3.10 - 3.13 (https://www.python.org/downloads/, tick *Add python.exe to PATH*).

```bat
cd Customer-Churn-Analysis
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Execution Commands

```bat
python main.py                          :: everything: clean, EDA, SQL, train, evaluate, Power BI export, reports
python main.py --step clean eda         :: selected steps (validate clean eda database train evaluate powerbi report)
python main.py --quick                  :: fast smoke run with tiny tuning grids
python src\predict_churn.py             :: score the held-out test customers -> outputs\predictions\
python src\predict_churn.py --input my_customers.csv --output outputs\predictions\my_scores.csv
python src\predict_churn.py --customer-id 7590-VHVEG
streamlit run dashboard\app.py          :: interactive web app (http://localhost:8501)
python -m unittest discover -s tests -v :: unit tests
```
Or simply double-click **`run_project.bat`** (creates the venv, installs, runs the pipeline and tests, offers to launch Streamlit).
Logs are written to `logs\churn_project.log`.

## SQL Setup

SQLite works with no setup (`python main.py --step clean database`). MySQL 8 instructions, `LOAD DATA` import and the
`customer_churn_db` schema are in `sql/import_instructions.md`. The 15 analysis queries are in `sql/churn_analysis.sql`
and their results are exported to `outputs/sql_results/`.

## Power BI Dashboard Instructions

> **A `.pbix` file is not included.** Power BI Desktop is Windows-only and was not available when this project was built;
> a fake or hand-written `.pbix` would be invalid, so none was produced.

Everything needed to build it in ~30-45 minutes is provided: `powerbi/data/customer_churn.csv` (data source incl. out-of-sample
risk scores), `powerbi/power_query.m`, `powerbi/theme/churn_theme.json`, `powerbi/dax_measures.md` (the six required measures
plus supporting and risk measures) and `powerbi/dashboard_design.md` (step-by-step build, pixel layout of the 6 KPI cards,
5 slicers and 10 charts, validation checklist). Refresh: `python main.py`, then *Home > Refresh* in Power BI Desktop.

## Machine Learning Methodology

* **Split:** 80/20 stratified (seed 42): 5,634 train / 1,409 test customers.
* **Feature engineering:** services count, protection-services count, auto-pay flag, average monthly spend, charge-vs-history, new-customer flag, etc.
* **No leakage:** feature engineering, imputation, scaling and one-hot encoding are steps of a scikit-learn `Pipeline`, fitted on training folds only. The test set is used once for the final comparison (a unit test verifies scaler statistics come from training data only).
* **Imbalance (26.5 % churn):** balanced class weights (balanced sample weights for Gradient Boosting).
* **Models:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, each tuned by grid search with stratified 5-fold CV.
* **Selection:** best *cross-validated ROC-AUC* (not accuracy, not the test set). The decision threshold is then tuned for F1 on out-of-fold training predictions.
* **Risk scores:** every customer gets an out-of-sample score (cross-validated for training rows, hold-out for test rows) used by Power BI and Streamlit.

## Model Evaluation

| Model | CV ROC-AUC | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.845 | 0.771 | 0.552 | 0.727 | 0.627 | 0.841 |
| Decision Tree | 0.833 | 0.754 | 0.525 | 0.749 | 0.617 | 0.836 |
| Random Forest | 0.847 | 0.764 | 0.539 | 0.767 | 0.634 | 0.844 |
| **Gradient Boosting (selected)** | **0.849** | 0.772 | 0.551 | 0.762 | 0.640 | 0.845 |

Test metrics are at each model's tuned threshold (selected model: 0.57). The model catches about 76 % of churners while flagging
37 % of customers. Actual churn by model risk tier: **Low 4.9 %, Medium 21.5 %, High 56.0 %**. Top drivers (permutation importance):
Contract, tenure, InternetService, OnlineSecurity, MonthlyCharges. Differences between the top models are small (CV std ~ 0.01), so
the choice of Gradient Boosting over Random Forest/Logistic Regression is not a strong one; all three are reasonable.

## Screenshots

Generated charts (full set in `outputs/figures/`):

![Churn by contract](outputs/figures/05_churn_by_contract.png)
![High-risk segments](outputs/figures/23_insight_high_risk_segments.png)
![ROC and PR curves](outputs/figures/model_roc_pr_curves.png)
![Feature importance](outputs/figures/feature_importance.png)

Screenshots of the Streamlit app and Power BI dashboard are not included (neither could be run visually in the build environment); add yours to `outputs/screenshots/` after running them.

## Business Insights (computed from the data)

* 1,869 of 7,043 customers churned: **26.5 %**; they held $139,131 of monthly recurring revenue (30.5 %).
* Month-to-month contracts churn at **42.7 %** vs 2.8 % on two-year contracts; 89 % of churners were month-to-month.
* **47.4 %** first-year churn vs 17.1 % afterwards; 55 % of churners leave within 12 months.
* Fiber-optic 41.9 %, electronic-check payers 45.3 %, seniors 41.7 %; gender has no meaningful effect (26.9 % vs 26.2 %).
* Internet subscribers without tech support churn at 41.6 % vs 15.2 % with it (association, not proven causation).
* Riskiest large segment: month-to-month + fiber optic + electronic check, **60.4 %** churn (1,307 customers).

Prioritised recommendations: convert month-to-month customers to longer terms, build a first-year onboarding/early-warning programme, review
fiber-optic quality and pricing, bundle tech support/security, migrate check payers to auto-pay, and operationalise the model with control-group testing.
Full detail: `reports/business_insights.md` and `reports/Customer_Churn_Analysis_Report.pdf` (14 pages).

## Limitations

* No `.pbix` file (see above). The Power BI instructions have not been executed in Power BI Desktop.
* The MySQL path is untested (SQLite path is tested); the Streamlit app was smoke-tested with a stubbed `streamlit` module, not in a live browser.
* `run_project.bat` was written for Windows but could not be executed on the Linux build machine. Code was tested with Python 3.12 / pandas 3 / scikit-learn 1.9; `requirements.txt` allows older versions that were not tested.
* Single snapshot without dates: "trends" are over customer tenure. Findings are associations, and class-weighted scores rank risk rather than give calibrated probabilities.
* The grid search is moderate (4-30 combinations per model) to keep runtime short.

## Future Improvements

Probability calibration, SHAP explanations, cost-based threshold selection (retention cost vs lost revenue), survival analysis for time-to-churn,
A/B-test tracking of retention offers, scheduled retraining, a REST API for scoring, and a PBIX/PBIP project committed once built in Power BI Desktop.
