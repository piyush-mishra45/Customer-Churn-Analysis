-- SQLite version of schema.sql (used by src/database.py for the zero-setup default).
DROP TABLE IF EXISTS customer_churn;

CREATE TABLE customer_churn (
    customerID          TEXT    NOT NULL PRIMARY KEY,
    gender              TEXT    NOT NULL,
    SeniorCitizen       INTEGER NOT NULL,
    Partner             TEXT    NOT NULL,
    Dependents          TEXT    NOT NULL,
    tenure              INTEGER NOT NULL,
    PhoneService        TEXT    NOT NULL,
    MultipleLines       TEXT    NOT NULL,
    InternetService     TEXT    NOT NULL,
    OnlineSecurity      TEXT    NOT NULL,
    OnlineBackup        TEXT    NOT NULL,
    DeviceProtection    TEXT    NOT NULL,
    TechSupport         TEXT    NOT NULL,
    StreamingTV         TEXT    NOT NULL,
    StreamingMovies     TEXT    NOT NULL,
    Contract            TEXT    NOT NULL,
    PaperlessBilling    TEXT    NOT NULL,
    PaymentMethod       TEXT    NOT NULL,
    MonthlyCharges      REAL    NOT NULL,
    TotalCharges        REAL    NOT NULL,
    Churn               TEXT    NOT NULL,
    ChurnFlag           INTEGER NOT NULL,
    TenureGroup         TEXT    NOT NULL,
    MonthlyChargesBand  TEXT    NOT NULL,
    SeniorCitizenLabel  TEXT    NOT NULL,
    CustomerSegment     TEXT    NOT NULL
);

CREATE INDEX idx_churn    ON customer_churn (Churn);
CREATE INDEX idx_contract ON customer_churn (Contract);
CREATE INDEX idx_payment  ON customer_churn (PaymentMethod);
CREATE INDEX idx_internet ON customer_churn (InternetService);
CREATE INDEX idx_tenure   ON customer_churn (tenure);
