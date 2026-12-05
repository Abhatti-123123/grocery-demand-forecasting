# Grocery Demand Forecasting, Promotion Lift & AI Analyst (dunnhumby Complete Journey)

Household grocery transactions -> PySpark pipeline -> weekly demand forecasts + promotion lift
estimates -> Power BI exports -> an agentic AI analyst that answers merchandising questions.

## Data
dunnhumby "The Complete Journey" (2017, via `completejourney_py`): 2,469 households, 457 stores,
1,469,307 transactions, 92,331 products, 20,940,529 product-store-week promotion records.

## Headline results
| Question | Result |
|---|---|
| Data quality | Fuel / coupon "COUPON/MISC ITEMS" lines held **98.8% of raw quantity** (pump readings); excluded |
| Weekly category forecast (205 categories, walk-forward weeks 27-52, 5,517 forecasts) | Gradient boosting WAPE **16.6%** vs 21.1% for the 4-week average (**-21%**) |
| Does the promo plan help a simple forecast? | Yes, every refit: median-growth baseline 26.4% -> 24.9%; 4-week average 21.1% -> 20.6% |
| Promotion lift (903,935 product-store-weeks, product-store + week fixed effects) | Mailer **+10.9%**, price cut **+9.8%**, display **+4.4%** (all 95% CIs above zero) |
| Biggest department effects | Produce price cuts +19.3%, meat mailers +16.2%, packaged-meat price cuts +15.2% |

Details: `reports/dq_report.md`, `reports/forecast_results.md`, `reports/promo_lift.md`.

## Pipeline
| Step | Script | What | Output |
|---|---|---|---|
| 1 | `01_download.py` | Download raw tables | `data/raw/*.parquet` |
| 2 | `02_build_marts.py` | **PySpark**: DQ checks, remove non-merchandise, promo flags, weekly marts | `data/marts/weekly_{product_store,category}.parquet`, `reports/dq_report.md` |
| 3 | `03_forecast.py` | Walk-forward forecasts: naive, 4-week avg, median-growth baseline (+ promo surprise), gradient boosting | `reports/forecast_results.md` |
| 4 | `04_promo_lift.py` | Two-way fixed-effects lift regression, clustered SEs, by department | `reports/promo_lift.md` |
| 5 | `05_export_powerbi.py` | Tidy CSVs for the dashboard | `data/powerbi/*.csv` |
| 6 | `06_agent.py` | **Agentic AI analyst**: Claude decides which tools to call (DuckDB SQL over the marts, forecast accuracy, promo lift) and answers with cited numbers | console answer |
| 7 | Power BI Desktop | Dashboard: sales trend, forecast vs actual, lift by department | `dashboard/grocery.pbix` (planned) |

## Run
Conda env `grocery` (Python 3.11, OpenJDK 17, PySpark 3.5, DuckDB, anthropic).
```
cd src
python 01_download.py
python 02_build_marts.py
python 03_forecast.py
python 04_promo_lift.py
python 05_export_powerbi.py
python 06_agent.py --check                     # tools only, no API call
python 06_agent.py "Which department responds most to mailers?"   # needs ANTHROPIC_API_KEY
```

## Limits
- One year of data, so no year-over-year seasonality; weeks 27-52 are the test period.
- Transactions only record weeks an item sold, so lifts are conditional on a sale.
- Promotions are not randomized; fixed effects remove stable product-store and week differences, not targeting on unobserved shocks.
