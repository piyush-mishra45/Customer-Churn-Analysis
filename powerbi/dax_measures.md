# DAX Measures

All measures assume the table loaded from `powerbi/data/customer_churn.csv` is named **`customer_churn`**
(rename the query in Power Query if Power BI called it something else).
Create them in *Model view / Report view > Modeling > New measure* and put them in a display
folder called **KPIs**.

## 1. Core KPI measures (required)

```dax
Total Customers =
DISTINCTCOUNT(customer_churn[customerID])
```

```dax
Churned Customers =
CALCULATE(
    [Total Customers],
    customer_churn[Churn] = "Yes"
)
```

```dax
Retained Customers =
CALCULATE(
    [Total Customers],
    customer_churn[Churn] = "No"
)
```

```dax
Churn Rate =
DIVIDE(
    [Churned Customers],
    [Total Customers],
    0
)
```
Format: **Percentage, 1 decimal**.

```dax
Average Monthly Charges =
AVERAGE(customer_churn[MonthlyCharges])
```
Format: **Currency, 2 decimals**.

```dax
Average Tenure =
AVERAGE(customer_churn[tenure])
```
Format: **Decimal, 1 place** (unit: months).

## 2. Supporting measures (recommended)

```dax
Retention Rate =
DIVIDE([Retained Customers], [Total Customers], 0)
```

```dax
Overall Churn Rate =
CALCULATE([Churn Rate], ALL(customer_churn))
```
Use as a reference line on churn-rate charts (ignores slicers).

```dax
Churn Rate vs Overall (pp) =
([Churn Rate] - [Overall Churn Rate]) * 100
```

```dax
Monthly Revenue =
SUM(customer_churn[MonthlyCharges])
```

```dax
Monthly Revenue at Risk =
CALCULATE([Monthly Revenue], customer_churn[Churn] = "Yes")
```
Recurring monthly revenue that sits with customers who churned.

```dax
% Revenue Churned =
DIVIDE([Monthly Revenue at Risk], [Monthly Revenue], 0)
```

```dax
Average Total Charges =
AVERAGE(customer_churn[TotalCharges])
```

## 3. Model-based risk measures

These need the risk columns in the CSV (`RiskLevel`, `ChurnProbability`), which are produced by
`python main.py --step train` followed by `python main.py --step powerbi`.
Every score is out-of-sample (cross-validated for training rows, hold-out for test rows).

```dax
High-Risk Customers =
CALCULATE([Total Customers], customer_churn[RiskLevel] = "High")
```

```dax
High-Risk Share =
DIVIDE([High-Risk Customers], [Total Customers], 0)
```

```dax
Avg Churn Probability =
AVERAGE(customer_churn[ChurnProbability])
```

```dax
High-Risk Monthly Revenue =
CALCULATE([Monthly Revenue], customer_churn[RiskLevel] = "High")
```

```dax
Actual Churn Rate - High Risk =
CALCULATE([Churn Rate], customer_churn[RiskLevel] = "High")
```
A good sanity check: the actual churn rate of the "High" tier should be far above the overall rate.

## 4. Conditional-formatting helper

```dax
Churn Rate Colour =
SWITCH(
    TRUE(),
    [Churn Rate] >= [Overall Churn Rate] * 1.25, "#F2545B",   -- clearly above average
    [Churn Rate] <= [Overall Churn Rate] * 0.75, "#00B8D9",   -- clearly below average
    "#1E6FD9"
)
```
Use it in *Format > Columns > Color > fx > Field value*.

## 5. Sort-order tips

* `TenureGroup`, `MonthlyChargesBand` and `CustomerSegment` are prefixed so they already sort correctly alphabetically.
* Sort `Contract` manually: Month-to-month, One year, Two year (Column tools > Sort by column with a helper column, or order the visual by *Churn Rate*).
