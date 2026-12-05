# Data-quality report

| Check | Value |
|---|---|
| transactions rows | 1,469,307 |
| zero/negative quantity rows (dropped) | 8,869 |
| negative sales rows | 0 |
| duplicate rows | 0 |
| transactions with unknown product_id | 4,836 |
| products missing category | 540 |
| promotion rows | 20,940,529 |
| duplicate promotion keys (product, store, week) | 12,785 |
| non-merchandise rows (fuel, coupon/misc; dropped) | 18,644 |
| non-merchandise share of raw quantity | 98.8% |
| weekly_product_store rows | 1,323,819 |
| weekly_category rows | 14,589 |
| weeks covered | 53 |

Outputs: `weekly_product_store.parquet`, `weekly_category.parquet`