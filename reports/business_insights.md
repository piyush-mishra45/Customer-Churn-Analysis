# Customer Churn - Business Insights

_Generated 2026-12-05 from the IBM Telco Customer Churn dataset (7,043 customers). Every figure below is computed from the data; nothing is hard-coded._

## Headline numbers

| KPI | Value |
|---|---|
| Total customers | 7,043 |
| Churned customers | 1,869 |
| Retained customers | 5,174 |
| Churn rate | 26.5% |
| Average monthly charges | $64.76 |
| Average tenure | 32.4 months |
| Monthly revenue held by churned customers | $139,131 (30.5%) |

## Key findings

1. 1,869 of 7,043 customers churned - an overall churn rate of 26.5%; 5,174 customers were retained.
2. Contract type is the strongest single separator: Month-to-month customers churn at 42.7% versus 2.8% for Two year customers. 89% of all churners were on month-to-month plans.
3. Churn is concentrated early in the customer lifecycle: the first-12-month churn rate is 47.4% against 17.1% afterwards, and 55% of churners left within their first year. Churners had a mean tenure of 18.0 months versus 37.6 for retained customers.
4. Fiber optic internet customers churn at 41.9% (3,096 customers), compared with 7.4% for 'No'.
5. Electronic check payers churn at 45.3%, versus 15.2% for Credit card (automatic); automatic-payment customers churn at 16.0% against 34.7% for everyone else.
6. Among internet subscribers, customers WITHOUT tech support churn at 41.6% vs 15.2% with it; without online security 41.8% vs 14.6% with it (association, not proof of causation).
7. Senior citizens churn at 41.7% compared with 23.6% for non-seniors.
8. Gender shows a negligible difference: Female 26.9% vs Male 26.2%.
9. Churn is highest in the '3. High ($70-90)' monthly-charge band (38.0%); churners pay on average $74.44/month vs $61.27 for retained customers.
10. Churned customers represent $139,131 of $456,117 monthly recurring revenue (30.5%), roughly $1,669,570 per year.
11. Highest-risk segment (min. 100 customers): Month-to-month + Fiber optic internet + Electronic check - 60.4% churn across 1,307 customers.

## Churn rate by segment

**Contract**

| Contract | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Month-to-month | 3,875 | 1,655 | 42.7% |
| One year | 1,473 | 166 | 11.3% |
| Two year | 1,695 | 48 | 2.8% |

**Internet service**

| Internet service | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| DSL | 2,421 | 459 | 19.0% |
| Fiber optic | 3,096 | 1,297 | 41.9% |
| No | 1,526 | 113 | 7.4% |

**Payment method**

| Payment method | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Bank transfer (automatic) | 1,544 | 258 | 16.7% |
| Credit card (automatic) | 1,522 | 232 | 15.2% |
| Electronic check | 2,365 | 1,071 | 45.3% |
| Mailed check | 1,612 | 308 | 19.1% |

**Tenure group**

| Tenure group | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| 0-12 months | 2,186 | 1,037 | 47.4% |
| 13-24 months | 1,024 | 294 | 28.7% |
| 25-48 months | 1,594 | 325 | 20.4% |
| 49-72 months | 2,239 | 213 | 9.5% |

**Customer segment**

| Customer segment | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| 1. New month-to-month (<=12m) | 1,994 | 1,024 | 51.4% |
| 2. Established month-to-month | 1,881 | 631 | 33.5% |
| 3. Contract - high spend (>=$70) | 1,487 | 163 | 11.0% |
| 4. Contract - standard spend | 1,681 | 51 | 3.0% |

## Machine-learning model

* Selected model: **Gradient Boosting**, chosen by the best cross-validated ROC-AUC (5-fold stratified CV on the training set), not by accuracy.
* Hold-out test set (1,409 customers): ROC-AUC **0.845**, PR-AUC 0.657, precision 0.551, recall 0.762, F1 0.640, accuracy 0.772 at a decision threshold of 0.57 (chosen on out-of-fold training predictions).
* Top drivers (permutation importance on the test set): Contract (0.089), tenure (0.059), InternetService (0.010), OnlineSecurity (0.007), MonthlyCharges (0.006), TotalCharges (0.005).

| Model risk tier | Customers | Actual churn rate |
|---|---:|---:|
| Low | 3,011 | 4.9% |
| Medium | 1,554 | 21.5% |
| High | 2,478 | 56.0% |

## Recommendations

1. **[High] Convert month-to-month customers to longer contracts** - Month-to-month churn is 42.7% vs 11.3% (one-year) and 2.8% (two-year). _Action:_ Offer loyalty pricing, a free add-on or a bill credit for moving to a 12/24-month term; trigger the offer around months 3-6 when the switching decision is still open.
2. **[High] Build a first-year onboarding and early-warning programme** - 55% of churners leave in year one (first-year churn 47.4%). _Action:_ Run welcome calls, a 30/60/90-day check-in and proactive service-quality checks; route customers scored 'High' by the churn model to a retention team.
3. **[High] Investigate service quality and pricing for Fiber optic internet** - Fiber optic customers churn at 41.9% (3,096 customers). _Action:_ Run a root-cause review (outages, speed vs. promise, competitor offers) and test price-lock or speed-guarantee offers on this base.
4. **[Medium] Bundle tech support and online security** - Internet subscribers without tech support churn at 41.6% vs 15.2% with it. _Action:_ Offer a free 3-6 month trial of support/security to at-risk subscribers and measure the retention lift with an A/B test (the data shows association, so validate causality before scaling).
5. **[Medium] Migrate Electronic check customers to automatic payment** - Electronic check churn is 45.3%; automatic-payment customers churn at 16.0%. _Action:_ Offer a small one-off incentive for enrolling in auto-pay and simplify the enrolment journey.
6. **[Medium] Prioritise the '1. New month-to-month (<=12m)' segment** - This segment has 51.4% churn across 1,994 customers. _Action:_ Use it as the first target list for retention campaigns, then refine with the model's churn probability.
7. **[Ongoing] Operationalise the churn model** - Churned customers carry about $139,131 of monthly recurring revenue. _Action:_ Score customers monthly, review the High-risk list weekly, track campaign uplift against a control group and retrain the model on a schedule.

## Caveats

* The data is a single snapshot with no calendar dates, so churn *trends* are expressed over customer tenure, not time.
* Relationships (e.g. tech support vs churn) are associations; test interventions with a controlled experiment before scaling.
* Class imbalance (about 1 in 4 customers churn) is handled with class weights, so predicted probabilities are not calibrated absolute probabilities - use them to rank customers.
