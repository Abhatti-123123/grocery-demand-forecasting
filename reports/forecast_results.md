# Does the promotion plan improve weekly demand forecasts?

- 205 categories sold every week; walk-forward test weeks 27-52; 5,517 category-week forecasts

| Model | WAPE | MAE (units) | RMSE (units) |
|---|---|---|---|
| Naive (last week) | 26.29% | 44.1 | 114.1 |
| 4-week moving average | 21.10% | 35.4 | 82.9 |
| Baseline: median growth | 26.43% | 44.3 | 111.4 |
| Baseline + promo surprise | 24.90% | 41.7 | 106.0 |
| 4-week average + promo surprise | 20.57% | 34.5 | 81.0 |
| Gradient boosting (benchmark) | 16.57% | 27.8 | 62.9 |

## Incremental value of the promo surprise

### Walmart-style: median-growth baseline
- WAPE 26.43% -> 24.90% (+5.8% relative reduction)
- RMSE 111.4 -> 106.0 (+4.8%)
- MAE  44.3 -> 41.7 (+5.8%)

### Strong baseline: 4-week average
- WAPE 21.10% -> 20.57% (+2.5% relative reduction)
- RMSE 82.9 -> 81.0 (+2.3%)
- MAE  35.4 -> 34.5 (+2.5%)

## Coefficient stability across walk-forward refits (log units per 1.0 change in promo share)

| Term | Mean | Min | Max |
|---|---|---|---|
| d_share_on_display | +0.919 | +0.668 | +1.548 |
| d_share_in_mailer | +0.318 | +0.288 | +0.386 |
| d_share_price_cut | +0.780 | +0.620 | +0.855 |
| holiday | +0.004 | -0.058 | +0.041 |
| ma4:s_share_on_display | +0.586 | +0.374 | +0.987 |
| ma4:s_share_in_mailer | +0.384 | +0.359 | +0.426 |
| ma4:s_share_price_cut | +0.649 | +0.563 | +0.695 |
| ma4:holiday | +0.003 | -0.057 | +0.037 |