-- =====================================================================
-- Customer churn analysis queries
-- Written in the common subset of MySQL 8 and SQLite so the SAME file runs on both
-- (src/database.py executes it on SQLite; run it in MySQL Workbench / mysql CLI too).
-- Each query starts with a marker line "-- Qnn: title" which database.py uses to name the result.
-- NOTE: the dataset has no calendar dates, so "trends" are expressed over customer tenure.
-- =====================================================================

-- Q01: Total customers
SELECT COUNT(*) AS total_customers
FROM customer_churn;

-- Q02: Total churned customers
SELECT COUNT(*) AS churned_customers
FROM customer_churn
WHERE Churn = 'Yes';

-- Q03: Total retained customers
SELECT COUNT(*) AS retained_customers
FROM customer_churn
WHERE Churn = 'No';

-- Q04: Churn rate percentage
SELECT COUNT(*)                                                   AS total_customers,
       SUM(ChurnFlag)                                             AS churned_customers,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2)                AS churn_rate_pct
FROM customer_churn;

-- Q05: Churn by gender
SELECT gender,
       COUNT(*)                                    AS customers,
       SUM(ChurnFlag)                              AS churned,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY gender
ORDER BY churn_rate_pct DESC;

-- Q06: Churn by contract
SELECT Contract,
       COUNT(*)                                    AS customers,
       SUM(ChurnFlag)                              AS churned,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- Q07: Churn by payment method
SELECT PaymentMethod,
       COUNT(*)                                    AS customers,
       SUM(ChurnFlag)                              AS churned,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;

-- Q08: Average monthly charges (overall, churned and retained)
SELECT 'All customers' AS customer_group, ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
FROM customer_churn
UNION ALL
SELECT 'Churned', ROUND(AVG(MonthlyCharges), 2)
FROM customer_churn
WHERE Churn = 'Yes'
UNION ALL
SELECT 'Retained', ROUND(AVG(MonthlyCharges), 2)
FROM customer_churn
WHERE Churn = 'No';

-- Q09: Average tenure in months (overall, churned and retained)
SELECT 'All customers' AS customer_group, ROUND(AVG(tenure), 2) AS avg_tenure_months
FROM customer_churn
UNION ALL
SELECT 'Churned', ROUND(AVG(tenure), 2)
FROM customer_churn
WHERE Churn = 'Yes'
UNION ALL
SELECT 'Retained', ROUND(AVG(tenure), 2)
FROM customer_churn
WHERE Churn = 'No';

-- Q10: Highest-risk customer segments (contract x internet x payment, at least 50 customers)
SELECT Contract,
       InternetService,
       PaymentMethod,
       COUNT(*)                                    AS customers,
       SUM(ChurnFlag)                              AS churned,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY Contract, InternetService, PaymentMethod
HAVING COUNT(*) >= 50
ORDER BY churn_rate_pct DESC, customers DESC
LIMIT 10;

-- Q11: Customer retention analysis by tenure group
SELECT TenureGroup,
       COUNT(*)                                          AS customers,
       SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END)     AS retained,
       ROUND(100.0 * SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END) / COUNT(*), 2) AS retention_rate_pct,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2)       AS churn_rate_pct
FROM customer_churn
GROUP BY TenureGroup
ORDER BY TenureGroup;

-- Q12: Monthly revenue analysis by contract (recurring revenue held by churned customers)
SELECT Contract,
       COUNT(*)                                                                 AS customers,
       ROUND(SUM(MonthlyCharges), 2)                                            AS monthly_revenue,
       ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END), 2)    AS monthly_revenue_churned,
       ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END)
             / SUM(MonthlyCharges), 2)                                          AS pct_revenue_churned,
       ROUND(AVG(MonthlyCharges), 2)                                            AS avg_monthly_charge
FROM customer_churn
GROUP BY Contract
ORDER BY monthly_revenue DESC;

-- Q12B: Monthly revenue analysis - overall and by churn status
SELECT Churn,
       COUNT(*)                                     AS customers,
       ROUND(SUM(MonthlyCharges), 2)                AS monthly_revenue,
       ROUND(AVG(MonthlyCharges), 2)                AS avg_monthly_charge,
       ROUND(SUM(TotalCharges), 2)                  AS lifetime_revenue
FROM customer_churn
GROUP BY Churn
ORDER BY Churn;

-- Q13: Customer segmentation (same definition as CustomerSegment in the cleaned data)
SELECT segment,
       COUNT(*)                                    AS customers,
       SUM(ChurnFlag)                              AS churned,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
       ROUND(AVG(MonthlyCharges), 2)               AS avg_monthly_charge,
       ROUND(AVG(tenure), 1)                       AS avg_tenure
FROM (
    SELECT ChurnFlag, MonthlyCharges, tenure,
           CASE
               WHEN Contract = 'Month-to-month' AND tenure <= 12 THEN '1. New month-to-month (<=12m)'
               WHEN Contract = 'Month-to-month'                  THEN '2. Established month-to-month'
               WHEN MonthlyCharges >= 70                         THEN '3. Contract - high spend (>=$70)'
               ELSE                                                   '4. Contract - standard spend'
           END AS segment
    FROM customer_churn
) AS segmented
GROUP BY segment
ORDER BY segment;

-- Q14: Churn trend across customer tenure (6-month cohorts; dataset has no calendar dates)
SELECT (tenure - (tenure % 6))                     AS tenure_bucket_start_month,
       COUNT(*)                                    AS customers,
       SUM(ChurnFlag)                              AS churned,
       ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY (tenure - (tenure % 6))
ORDER BY tenure_bucket_start_month;
