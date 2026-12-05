-- =====================================================================
-- MySQL 8.x schema for the Customer Churn project
-- Run with:  mysql -u root -p < sql/schema.sql
-- =====================================================================
CREATE DATABASE IF NOT EXISTS customer_churn_db
    CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE customer_churn_db;

DROP TABLE IF EXISTS customer_churn;

CREATE TABLE customer_churn (
    customerID          VARCHAR(20)    NOT NULL,
    gender              VARCHAR(10)    NOT NULL,
    SeniorCitizen       TINYINT        NOT NULL,
    Partner             VARCHAR(3)     NOT NULL,
    Dependents          VARCHAR(3)     NOT NULL,
    tenure              INT            NOT NULL,
    PhoneService        VARCHAR(3)     NOT NULL,
    MultipleLines       VARCHAR(20)    NOT NULL,
    InternetService     VARCHAR(15)    NOT NULL,
    OnlineSecurity      VARCHAR(20)    NOT NULL,
    OnlineBackup        VARCHAR(20)    NOT NULL,
    DeviceProtection    VARCHAR(20)    NOT NULL,
    TechSupport         VARCHAR(20)    NOT NULL,
    StreamingTV         VARCHAR(20)    NOT NULL,
    StreamingMovies     VARCHAR(20)    NOT NULL,
    Contract            VARCHAR(20)    NOT NULL,
    PaperlessBilling    VARCHAR(3)     NOT NULL,
    PaymentMethod       VARCHAR(30)    NOT NULL,
    MonthlyCharges      DECIMAL(8,2)   NOT NULL,
    TotalCharges        DECIMAL(10,2)  NOT NULL,
    Churn               VARCHAR(3)     NOT NULL,
    -- derived columns created by src/data_cleaning.py
    ChurnFlag           TINYINT        NOT NULL,
    TenureGroup         VARCHAR(20)    NOT NULL,
    MonthlyChargesBand  VARCHAR(30)    NOT NULL,
    SeniorCitizenLabel  VARCHAR(15)    NOT NULL,
    CustomerSegment     VARCHAR(40)    NOT NULL,
    PRIMARY KEY (customerID),
    INDEX idx_churn (Churn),
    INDEX idx_contract (Contract),
    INDEX idx_payment (PaymentMethod),
    INDEX idx_internet (InternetService),
    INDEX idx_tenure (tenure)
) ENGINE=InnoDB;
