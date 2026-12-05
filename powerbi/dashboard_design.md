# Power BI Dashboard Design Guide

> **Status:** an actual `.pbix` file was **not** generated. Power BI Desktop is a Windows-only application and was not
> available when this project was built, and a `.pbix` cannot be produced honestly outside of it.
> Everything needed to build the file in about 30-45 minutes is included: the data source, theme, Power Query script,
> DAX measures and a pixel-level layout specification.

## 1. Build steps

1. Open **Power BI Desktop** > *Home > Get data > Text/CSV* > select `powerbi/data/customer_churn.csv` > **Transform Data**.
   (Alternatively paste `powerbi/power_query.m` into a Blank Query and fix the path.) Check the column types, then **Close & Apply**.
2. Rename the table to `customer_churn` (right-click the query in the Queries pane).
3. *View > Themes > Browse for themes* > choose `powerbi/theme/churn_theme.json`.
4. Create the measures from `powerbi/dax_measures.md`.
5. *View > Page view > Actual size*, set *Format page > Canvas settings > Type = Custom, 1280 x 720*.
6. Add the visuals using the layout below. Use *View > Show gridlines* and *Snap to grid* for consistent spacing.
7. Save as `Customer_Churn_Dashboard.pbix`.

**Refresh:** run `python main.py` (or `python main.py --step clean --step train --step powerbi`) to regenerate the CSV,
then in Power BI Desktop click **Home > Refresh**. If you move the project, update the path in *Transform data > Data source settings*.

## 2. Visual identity

| Element | Value |
|---|---|
| Page background | `#F3F7FC` (light) - or `#0B1F3A` if you prefer the dark-navy variant (then use white text) |
| Card / visual background | `#FFFFFF`, 1 px border `#DCE6F2`, 8 px radius |
| Primary accent | Blue `#1E6FD9` |
| Secondary accent | Cyan `#00B8D9` |
| Churn / alert colour | Coral `#F2545B` |
| Text | Navy `#0B1F3A` (titles), `#3A4A63` (labels) |
| Typography | Segoe UI Semibold 13 pt (titles), Segoe UI 10 pt (labels), Segoe UI Semibold 28 pt (KPI values) |
| Spacing | 16 px outer margin, 12 px gutter between visuals, everything aligned to an 8 px grid |

## 3. Page 1 - "Churn Overview" (1280 x 720)

Header band (y = 0-56): title **Customer Churn Dashboard** (Segoe UI Semibold 20 pt, navy) and a subtitle
"IBM Telco dataset - 7,043 customers" (text box, 10 pt, grey).

### Slicer row (y = 64-104) - five dropdown slicers, 232 x 40 px each, 12 px gutter

| # | Field | Style |
|---|---|---|
| 1 | `customer_churn[gender]` | Dropdown |
| 2 | `customer_churn[Contract]` | Dropdown |
| 3 | `customer_churn[InternetService]` | Dropdown |
| 4 | `customer_churn[PaymentMethod]` | Dropdown |
| 5 | `customer_churn[SeniorCitizenLabel]` | Dropdown |

Enable *Slicer settings > Selection > Multi-select with Ctrl* and add a **Clear all slicers** button (bookmark) at the far right.

### KPI cards (y = 112-192) - six cards, 196 x 80 px each, 12 px gutter

| Card | Measure | Format |
|---|---|---|
| Total Customers | `[Total Customers]` | #,0 |
| Churned Customers | `[Churned Customers]` | #,0 (value in coral) |
| Retained Customers | `[Retained Customers]` | #,0 |
| Churn Rate | `[Churn Rate]` | 0.0% (value in coral) |
| Avg Monthly Charges | `[Average Monthly Charges]` | $#,0.00 |
| Avg Tenure (months) | `[Average Tenure]` | 0.0 |

### Chart grid (y = 204-704) - 4 columns x 2 rows of 304 x 244 px visuals (12 px gutter), plus the bottom band

| Position | Visual | Type | Fields |
|---|---|---|---|
| Row 1, col 1 | Customer Churn vs Retention | Donut | Legend `Churn`; Values `[Total Customers]`; colours Yes = coral, No = blue |
| Row 1, col 2 | Churn by Contract | Clustered column | Axis `Contract`; Values `[Churn Rate]`; constant line = `[Overall Churn Rate]` |
| Row 1, col 3 | Churn by Gender | Clustered column | Axis `gender`; Values `[Churn Rate]` |
| Row 1, col 4 | Churn by Internet Service | Clustered column | Axis `InternetService`; Values `[Churn Rate]` |
| Row 2, col 1 | Churn by Payment Method | Clustered bar (horizontal) | Axis `PaymentMethod`; Values `[Churn Rate]`; sort descending |
| Row 2, col 2 | Churn by Tenure | Column + line | Axis `TenureGroup`; Columns `[Total Customers]`; Line `[Churn Rate]` |
| Row 2, col 3 | Churn by Monthly Charges | Column + line | Axis `MonthlyChargesBand`; Columns `[Total Customers]`; Line `[Churn Rate]` |
| Row 2, col 4 | Churn by Senior Citizen | Clustered column | Axis `SeniorCitizenLabel`; Values `[Churn Rate]` |

For every `[Churn Rate]` visual: data labels on (0.0%), gridlines light grey, Y-axis title off, tooltip = customers + churned.

## 4. Page 2 - "Segments & Risk" (1280 x 720)

Reuse the slicer row and header. Add a *Page navigator* (Insert > Buttons > Navigator > Page navigator) top right.

| Position (x, y, w, h) | Visual | Type | Fields |
|---|---|---|---|
| 16, 112, 620, 280 | **Customer Segmentation** | Clustered bar | Axis `CustomerSegment`; Values `[Churn Rate]`; tooltip `[Total Customers]`, `[Monthly Revenue at Risk]` |
| 648, 112, 616, 280 | **Segment size vs churn** | Scatter | X `[Total Customers]`, Y `[Churn Rate]`, Details `CustomerSegment`, Size `[Monthly Revenue]` |
| 16, 404, 400, 300 | **High-Risk Customer Analysis (tiers)** | 100 % stacked column | Axis `RiskLevel` (Low, Medium, High); Values `[Total Customers]`; second card: `[Actual Churn Rate - High Risk]` |
| 428, 404, 400, 300 | **High-risk revenue** | Cards + column | `[High-Risk Customers]`, `[High-Risk Monthly Revenue]`; Axis `Contract` |
| 840, 404, 424, 300 | **Top high-risk customers** | Table | `customerID`, `Contract`, `InternetService`, `tenure`, `MonthlyCharges`, `ChurnProbability`; filter `RiskLevel = High`; Top N 20 by `ChurnProbability` |

Add a *Decomposition tree* (optional third page) with Analyze = `[Churned Customers]` and Explain by = `Contract`, `InternetService`,
`PaymentMethod`, `TenureGroup`, `TechSupport`.

## 5. Interactions and tooltips

* Keep default cross-filtering between all visuals; disable it from the donut to the KPI cards if you want KPIs to respond to slicers only.
* Create a tooltip page (320 x 240) showing `[Total Customers]`, `[Churned Customers]`, `[Churn Rate]` and `[Average Monthly Charges]`; assign it to the churn-rate charts.
* Sync the five slicers across both pages (*View > Sync slicers*).

## 6. Validation checklist (compare with `outputs/sql_results/` and `data/processed/data_quality_report.json`)

With no slicer selected the cards must show exactly the values computed by the pipeline:
**7,043 customers - 1,869 churned - 5,174 retained - 26.5 % churn rate - $64.76 average monthly charge - 32.4 months average tenure.**
