# Dataset

**IBM Telco Customer Churn** (sample dataset published by IBM, hosted on Kaggle).

* Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
* File: `WA_Fn-UseC_-Telco-Customer-Churn.csv` - 7,043 rows x 21 columns, one row per customer
* Target: `Churn` (Yes/No)

## Download / placement instructions

The file is already included at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. To use a fresh copy:

1. Sign in to Kaggle and open the dataset page above, click **Download**, and unzip.
2. Copy `WA_Fn-UseC_-Telco-Customer-Churn.csv` into `data\raw\` (keep the exact file name).
3. Or with the Kaggle CLI: `kaggle datasets download -d blastchar/telco-customer-churn -p data\raw --unzip`

If the file is missing, `python main.py` stops with a message telling you where to put it.

## Automatic validation

`src/data_cleaning.py` validates the file on every run: required columns, non-empty file, unique customer IDs, allowed values
for every categorical column, numeric ranges. Fatal problems abort the pipeline; softer problems are logged as warnings
and stored in `data/processed/data_quality_report.json`.

## Folders

| Path | Content |
|---|---|
| `data/raw/` | Original, untouched CSV |
| `data/processed/` | `telco_churn_clean.csv` (readable categories + derived columns), `telco_churn_encoded.csv` (numeric), `data_quality_report.json`, SQLite database |
| `data/sample/` | `telco_sample_100_rows.csv` (first 100 raw rows, used by unit tests) and `sample_customers_for_upload.csv` (100 random customers without the `Churn` column, for testing the Streamlit CSV upload) |

See `data_dictionary.md` for every column.
