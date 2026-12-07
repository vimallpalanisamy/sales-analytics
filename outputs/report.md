# Sales Analytics Report

Data: 9,993 order lines, 2015-01-03 to 2018-12-30

## KPIs

- Revenue: ₹22,96,919
- Profit: ₹2,86,409 (12.47% margin)
- Orders: 5,009 | Customers: 793 | AOV: ₹458.56

## Key findings

1. Revenue grew from ₹4,83,966 (2015) to ₹7,33,215 (2018), but the overall margin is only 12.5% and 19% of order lines lose money.
2. Discounts above 20% are the main profit leak: they make up 13.9% of order lines and 15.8% of revenue, yet generate -₹1,35,364 profit and 88.7% of all losses (Mann-Whitney p<0.001, Spearman rho=-0.645).
3. Loss-making sub-categories: Tables (-₹17,725), Bookcases (-₹3,473), Supplies (-₹1,189).
4. Copiers is the most profitable sub-category (₹55,618 at 37.2% margin).
5. 10 states are unprofitable overall; the worst is Texas (-₹25,729).
6. RFM + K-Means (k=4, silhouette 0.26) finds 'Champions': 258 customers producing 53.6% of revenue.
7. Forecast backtest on 2018-01..2018-12: best model 'Log-linear trend + month seasonality' has MAPE 22.0% vs 24.5% for a seasonal-naive baseline and 66.0% for a moving average.

## Recommendations

1. Cap discounts at 20% (or require approval above it); re-price or stop deep-discounting the loss-making sub-categories.
2. Review pricing/supplier cost for the unprofitable sub-categories before further promotion.
3. Investigate unprofitable states for shipping cost and discount policy differences.
4. Run retention campaigns for the 'Lapsed' segment and loyalty offers for 'Champions'.
5. Plan inventory and staffing against the seasonal forecast (Q4 peak).

## Forecast backtest (hold-out year)

| Model | MAPE % | MAE (₹) |
|---|---|---|
| Moving average (3m) | 66.0 | ₹26,606 |
| Seasonal naive | 24.5 | ₹15,468 |
| Seasonal naive x YoY growth | 27.6 | ₹14,574 |
| Log-linear trend + month seasonality | 22.0 | ₹12,793 |

## Data quality log

- rows_raw: 10800
- non_order_rows_dropped: 806
- duplicate_rows_dropped: 1
- missing_postal_code: 11
- invalid_ship_dates: 0
- non_positive_sales: 0
- discount_out_of_range: 0
- remaining_nulls_core_cols: 0
- sales_outliers_flagged_not_removed: 668
- rows_clean: 9993
- date_range: ['2015-01-03', '2018-12-30']
