"""Step 3: does the promotion plan add forecasting value beyond a strong baseline?

Same logic as the Walmart revenue-nowcast project, applied to grocery categories:
  Baseline  : last week's units x the category's median past week-over-week growth
              (Walmart: last quarter's revenue x median seasonal growth for that transition)
  Enhanced  : baseline + a "promo surprise" term: the change in the category's display,
              mailer and price-cut intensity vs last week, fitted by OLS on past weeks only
              (Walmart: baseline + deseasoned retail-sales surprise)
  Benchmark : gradient boosting on lags + promo plan (non-linear comparison)

Promo intensity is set by the retailer before the week starts, so it is known at forecast time.
Test: walk-forward over weeks 27-52 (each week forecast from a model fit on earlier weeks only).
Week 53 is a partial week and is excluded.

Outputs: reports/forecast_results.md, data/marts/forecast_predictions.parquet,
         data/marts/forecast_coefficients.parquet
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from spark_utils import MARTS, REPORTS

FIRST_TEST_WEEK, LAST_WEEK = 27, 52
HOLIDAY_WEEKS = {47, 51, 52}  # Thanksgiving, Christmas, New Year
PROMO = ["share_on_display", "share_in_mailer", "share_price_cut"]
SURPRISE = [f"d_{c}" for c in PROMO]
SURPRISE_MA = [f"s_{c}" for c in PROMO]


def metrics(actual: pd.Series, forecast: pd.Series) -> dict:
    err = actual - forecast
    return {
        "WAPE": float(err.abs().sum() / actual.sum()),
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
    }


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["product_category", "week"]).copy()
    by = df.groupby("product_category")
    df["lag1"] = by["units"].shift(1)
    df["lag2"] = by["units"].shift(2)
    df["ma4"] = by["units"].transform(lambda s: s.shift(1).rolling(4).mean())
    df["growth"] = np.log(df["units"] / df["lag1"])
    # Baseline growth: median of the category's growth over all *earlier* weeks (expanding window).
    df["base_growth"] = by["growth"].transform(lambda s: s.shift(1).expanding(min_periods=4).median())
    for c in PROMO:
        # promo surprise vs last week (pairs with the growth baseline)
        df[f"d_{c}"] = df[c] - by[c].shift(1)
        # promo surprise vs the category's own 4-week average (pairs with the 4-week-average baseline)
        df[f"s_{c}"] = df[c] - by[c].transform(lambda s: s.shift(1).rolling(4).mean())
    df["log_vs_ma4"] = np.log(df["units"] / df["ma4"])
    df["holiday"] = df["week"].isin(HOLIDAY_WEEKS).astype(int)
    df["cat_code"] = df["product_category"].astype("category").cat.codes
    return df


def main() -> None:
    cat = pd.read_parquet(MARTS / "weekly_category.parquet")
    cat = cat[cat["week"] <= LAST_WEEK]
    # Keep categories sold in every week (stable series).
    n_weeks = cat.groupby("product_category")["week"].nunique()
    cat = cat[cat["product_category"].isin(n_weeks[n_weeks == LAST_WEEK].index)]

    df = build_features(cat).dropna(subset=["lag1", "lag2", "ma4", "base_growth"] + SURPRISE + SURPRISE_MA)
    gbm_feats = ["lag1", "lag2", "ma4", "holiday", "cat_code"] + PROMO + SURPRISE

    preds, coefs = [], []
    for wk in range(FIRST_TEST_WEEK, LAST_WEEK + 1):
        train, test = df[df["week"] < wk], df[df["week"] == wk]
        out = test[["department", "product_category", "week", "units", "lag1", "ma4"]].copy()

        # 1) Baseline (Walmart-style seasonal median growth)
        out["baseline"] = test["lag1"] * np.exp(test["base_growth"])

        # 2) Baseline + promo surprise: explain the baseline's growth miss with the promo change
        X_cols = SURPRISE + ["holiday"]
        ols = LinearRegression().fit(train[X_cols], train["growth"] - train["base_growth"])
        out["promo_model"] = test["lag1"] * np.exp(test["base_growth"] + ols.predict(test[X_cols]))
        coefs.append({"week": wk, **dict(zip(X_cols, ols.coef_))})

        # 2b) Strong baseline (4-week average) + promo surprise vs its own 4-week average
        S_cols = SURPRISE_MA + ["holiday"]
        ols_ma = LinearRegression().fit(train[S_cols], train["log_vs_ma4"])
        out["ma4_promo"] = test["ma4"] * np.exp(ols_ma.predict(test[S_cols]))
        coefs[-1].update({f"ma4:{k}": v for k, v in zip(S_cols, ols_ma.coef_)})

        # 3) Gradient boosting benchmark
        gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                            categorical_features=[gbm_feats.index("cat_code")],
                                            random_state=0)
        gbm.fit(train[gbm_feats], np.log1p(train["units"]))
        out["gbm"] = np.expm1(gbm.predict(test[gbm_feats]))
        preds.append(out)

    p = pd.concat(preds, ignore_index=True)
    p.to_parquet(MARTS / "forecast_predictions.parquet", index=False)
    coef_df = pd.DataFrame(coefs)
    coef_df.to_parquet(MARTS / "forecast_coefficients.parquet", index=False)

    models = {
        "Naive (last week)": "lag1",
        "4-week moving average": "ma4",
        "Baseline: median growth": "baseline",
        "Baseline + promo surprise": "promo_model",
        "4-week average + promo surprise": "ma4_promo",
        "Gradient boosting (benchmark)": "gbm",
    }
    res = {name: metrics(p["units"], p[col]) for name, col in models.items()}

    def gain_lines(title: str, b: dict, e: dict) -> list:
        return [
            f"### {title}",
            f"- WAPE {b['WAPE']:.2%} -> {e['WAPE']:.2%} ({1 - e['WAPE'] / b['WAPE']:+.1%} relative reduction)",
            f"- RMSE {b['RMSE']:,.1f} -> {e['RMSE']:,.1f} ({1 - e['RMSE'] / b['RMSE']:+.1%})",
            f"- MAE  {b['MAE']:,.1f} -> {e['MAE']:,.1f} ({1 - e['MAE'] / b['MAE']:+.1%})",
            "",
        ]

    lines = [
        "# Does the promotion plan improve weekly demand forecasts?",
        "",
        f"- {p['product_category'].nunique()} categories sold every week; walk-forward test weeks "
        f"{FIRST_TEST_WEEK}-{LAST_WEEK}; {len(p):,} category-week forecasts",
        "",
        "| Model | WAPE | MAE (units) | RMSE (units) |",
        "|---|---|---|---|",
    ]
    lines += [f"| {k} | {v['WAPE']:.2%} | {v['MAE']:,.1f} | {v['RMSE']:,.1f} |" for k, v in res.items()]
    lines += [
        "",
        "## Incremental value of the promo surprise",
        "",
    ]
    lines += gain_lines("Walmart-style: median-growth baseline", res["Baseline: median growth"],
                        res["Baseline + promo surprise"])
    lines += gain_lines("Strong baseline: 4-week average", res["4-week moving average"],
                        res["4-week average + promo surprise"])
    lines += [
        "## Coefficient stability across walk-forward refits (log units per 1.0 change in promo share)",
        "",
        "| Term | Mean | Min | Max |",
        "|---|---|---|---|",
    ]
    for c in [c for c in coef_df.columns if c != "week"]:
        lines.append(f"| {c} | {coef_df[c].mean():+.3f} | {coef_df[c].min():+.3f} | {coef_df[c].max():+.3f} |")
    (REPORTS / "forecast_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
