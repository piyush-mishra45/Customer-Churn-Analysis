# Data Dictionary

## Original columns (raw file)

| Column | Type | Description | Values |
|---|---|---|---|
| customerID | text | Unique customer identifier | e.g. `7590-VHVEG` |
| gender | category | Customer gender | Female, Male |
| SeniorCitizen | binary | 1 if the customer is a senior citizen | 0, 1 |
| Partner | category | Has a partner | Yes, No |
| Dependents | category | Has dependents | Yes, No |
| tenure | integer | Months the customer has stayed with the company | 0 - 72 |
| PhoneService | category | Has phone service | Yes, No |
| MultipleLines | category | Has multiple phone lines | Yes, No, No phone service |
| InternetService | category | Internet provider type | DSL, Fiber optic, No |
| OnlineSecurity | category | Online security add-on | Yes, No, No internet service |
| OnlineBackup | category | Online backup add-on | Yes, No, No internet service |
| DeviceProtection | category | Device protection add-on | Yes, No, No internet service |
| TechSupport | category | Tech support add-on | Yes, No, No internet service |
| StreamingTV | category | Streams TV | Yes, No, No internet service |
| StreamingMovies | category | Streams movies | Yes, No, No internet service |
| Contract | category | Contract term | Month-to-month, One year, Two year |
| PaperlessBilling | category | Uses paperless billing | Yes, No |
| PaymentMethod | category | Payment method | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| MonthlyCharges | decimal | Amount charged per month (USD) | 18.25 - 118.75 |
| TotalCharges | decimal | Total amount charged to date (USD). Stored as text in the raw file; 11 blanks belong to tenure-0 customers | 0 - 8,684.80 |
| Churn | category (target) | Customer left within the last month | Yes, No |

## Columns added by the cleaning pipeline (`data/processed/telco_churn_clean.csv`)

| Column | Description |
|---|---|
| ChurnFlag | `Churn` as 1 (Yes) / 0 (No) |
| TenureGroup | `0-12 months`, `13-24 months`, `25-48 months`, `49-72 months` |
| MonthlyChargesBand | `1. Low (<$35)`, `2. Medium ($35-70)`, `3. High ($70-90)`, `4. Very high ($90+)` |
| SeniorCitizenLabel | `Senior` / `Non-Senior` (readable slicer values) |
| CustomerSegment | `1. New month-to-month (<=12m)`, `2. Established month-to-month`, `3. Contract - high spend (>=$70)`, `4. Contract - standard spend` |

## Columns added by the Power BI export (`powerbi/data/customer_churn.csv`)

| Column | Description |
|---|---|
| ChurnProbability | Model churn score, **out-of-sample** (cross-validated for training rows, hold-out for test rows) |
| RiskLevel | High (score >= decision threshold), Medium (>= half the threshold), Low |
| PredictedChurn | Yes/No at the tuned decision threshold |
| ScoreSource | `cross_validated_training` or `held_out_test` |

## Features engineered inside the model pipeline (not stored in files)

NumAddOnServices, NumProtectionServices, HasInternet, AutoPay, AvgMonthlySpend (TotalCharges / tenure), ChargeVsHistory
(MonthlyCharges - AvgMonthlySpend), IsNewCustomer (tenure <= 12), HasPartnerOrDependents.
