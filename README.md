# Sales Analytics: Where Is the Profit Leaking?

End-to-end analytics project on 4 years of retail order data (9,993 order lines, 5,009 orders, 793 customers, 2015-2018). It answers one business question: **revenue is growing, so why is the margin only 12.5%?**

The pipeline cleans the data, finds the profit leaks with statistical tests, segments customers with RFM + K-Means, forecasts revenue with a backtested model, and publishes everything in an interactive dashboard.

> **Data:** the public *Superstore* sample dataset (a widely used retail teaching dataset), not proprietary company data. The pipeline is schema-driven, so you can run it on your own export with `python run_all.py --data your_file.csv` if it uses the same columns.

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **Discounts above 20% are the biggest profit leak.** They are 13.9% of order lines and 15.8% of revenue, but lose ₹1,35,364 (~₹1.35L) and account for 88.7% of all losses. | Margin falls from 29.5% (no discount) to -10% (21-30%), -25% (31-50%) and -119% (51%+). Mann-Whitney p<0.001, Spearman rho = -0.65 |
| 2 | **Illustrative upside:** if the loss on >20% discounts were avoided, profit would rise from ₹2,86,397 (~₹2.86L) to about ₹4,21,761 (~₹4.22L, +47%). | Upper bound; ignores lost volume |
| 3 | **Furniture earns almost nothing.** It has ₹7,42,000 (~₹7.42L) revenue but a 2.5% margin (Technology 17.4%, Office Supplies 17.0%). Tables (-₹17,725), Bookcases (-₹3,473) and Supplies (-₹1,189) lose money. | Sub-category P&L |
| 4 | **10 states are unprofitable**, worst is Texas (-₹25,729). | State P&L |
| 5 | **Customer base is concentrated.** 258 "Champions" (of 793) produce 53.6% of revenue; 83 "Lapsed" customers produce 1.6%. | RFM + K-Means (k=4, silhouette 0.26) |
| 6 | **Revenue is seasonal and growing** (+29.5% in 2017, +20.4% in 2018) with a Q4 peak. | Monthly series + forecast |

Full numbers: `outputs/report.md` and `outputs/insights.json` (regenerated on every run).

## Methodology

- **Cleaning** (`src/cleaning.py`): removes 806 non-order rows (lookup tables appended to the source file) and 1 duplicate, parses dates, validates ranges, and logs every step. Outliers (668 very large orders) are *flagged, not deleted*, because they are real revenue.
- **Discount analysis** (`src/analysis.py`): margin by discount band, Mann-Whitney U test (>20% vs <=20%) and Spearman correlation.
- **Segmentation** (`src/segmentation.py`): Recency / Frequency / Monetary features, log-scaled and standardised, K-Means with k chosen from 3-5 by silhouette score. Silhouette scores are close for k=3/4/5 (0.25), so the segments are a practical grouping rather than sharply separated clusters.
- **Forecasting** (`src/forecasting.py`): four models compared on a held-out final year (2018):

  | Model | MAPE |
  |---|---|
  | 3-month moving average | 66.0% |
  | Seasonal naive | 24.5% |
  | Seasonal naive x YoY growth | 27.6% |
  | **Log-linear trend + month seasonality** | **22.0%** |

  The best model is refit on all data to forecast the next 6 months with an ~80% interval from backtest error. About 22% error on monthly revenue is moderate, and the forecast should be used for planning ranges, not exact targets.
- **Tests** (`tests/`): 7 pytest tests cover data validity, reconciliation of profit totals, that outliers are kept, RFM coverage and forecast sanity.

## Project structure

```
app.py                # interactive Streamlit web app
run_all.py            # one command runs the whole batch pipeline
src/
  cleaning.py         # load, validate, clean, feature engineering, quality log
  analysis.py         # KPIs, discount tests, profitability, generated insights
  segmentation.py     # RFM + K-Means
  forecasting.py      # backtested monthly revenue forecast
  charts.py           # matplotlib PNG charts
  dashboard.py        # embeds insights JSON into the HTML dashboard
dashboard/            # template.html -> index.html (interactive, Chart.js)
data/raw, data/processed
outputs/              # report.md, insights.json, charts/
tests/test_pipeline.py
.github/workflows/ci.yml
```

## Run it

### Option 1: Interactive Web App (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Upload your own retail CSV or explore the built-in dataset with interactive filters, a **What-If Discount Cap Simulator**, RFM segments, revenue forecasts, and downloadable reports. You can deploy `app.py` for free on **Streamlit Community Cloud**.

### Option 2: Batch Pipeline & Static Dashboard
```bash
pip install -r requirements.txt
python run_all.py          # ~5 seconds
python -m pytest -q        # 7 tests
# then open dashboard/index.html in a browser (needs internet for the Chart.js CDN)
```

## Limitations and next steps

- Sample dataset: findings illustrate the method, not a real company.
- Profit is taken from the source data; no cost breakdown (shipping, returns) is available.
- Only 4 years of history, so the seasonal forecast is noisy.
- Next: customer lifetime value, a discount-elasticity model, deploy the dashboard (Streamlit or GitHub Pages), schedule the pipeline.

## Resume bullets (pick 3-4)

- Built an end-to-end Python analytics pipeline (pandas, SciPy, scikit-learn, Matplotlib) on 10K retail order lines with automated cleaning, a data-quality log, 7 pytest tests and a one-command runner.
- Identified that discounts above 20% (14% of order lines) caused 89% of all losses (Mann-Whitney p<0.001); showed avoiding those losses could lift profit by up to 47%.
- Segmented 793 customers with RFM + K-Means (silhouette-selected k), finding that 258 "Champions" generate 54% of revenue.
- Backtested 4 forecasting models on a held-out year; the best (log-linear trend + seasonality) reached 22% MAPE vs 66% for a moving-average baseline.
- Built an interactive Chart.js dashboard whose numbers are generated from the pipeline, not hard-coded.
