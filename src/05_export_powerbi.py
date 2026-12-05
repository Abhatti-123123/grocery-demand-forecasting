"""Step 5: export tidy CSVs for the Power BI dashboard.

Outputs (data/powerbi/):
  weekly_category.csv   - units, sales, promo shares by department/category/week
  forecasts.csv         - actual vs each model's forecast, long format (one row per model)
  promo_lift.csv        - lift % with 95% CI, overall and by department
  model_accuracy.csv    - WAPE / MAE / RMSE per model
"""
import numpy as np
import pandas as pd

from spark_utils import MARTS, ROOT

OUT = ROOT / "data" / "powerbi"
MODEL_NAMES = {
    "lag1": "Naive (last week)", "ma4": "4-week average", "baseline": "Median-growth baseline",
    "promo_model": "Median growth + promo surprise", "ma4_promo": "4-week average + promo surprise",
    "gbm": "Gradient boosting",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    cat = pd.read_parquet(MARTS / "weekly_category.parquet")
    cat[cat["week"] <= 52].to_csv(OUT / "weekly_category.csv", index=False)

    p = pd.read_parquet(MARTS / "forecast_predictions.parquet")
    long = p.melt(id_vars=["department", "product_category", "week", "units"],
                  value_vars=list(MODEL_NAMES), var_name="model_key", value_name="forecast")
    long["model"] = long["model_key"].map(MODEL_NAMES)
    long["abs_error"] = (long["units"] - long["forecast"]).abs()
    long.drop(columns="model_key").to_csv(OUT / "forecasts.csv", index=False)

    acc = (long.groupby("model")
           .apply(lambda d: pd.Series({
               "WAPE": d["abs_error"].sum() / d["units"].sum(),
               "MAE": d["abs_error"].mean(),
               "RMSE": float(np.sqrt(((d["units"] - d["forecast"]) ** 2).mean())),
           }), include_groups=False)
           .reset_index().sort_values("WAPE"))
    acc.to_csv(OUT / "model_accuracy.csv", index=False)

    lift = pd.read_parquet(MARTS / "promo_lift.parquet")
    lift["promotion"] = lift["term"].map({"on_display": "In-store display", "in_mailer": "Weekly mailer",
                                          "on_price_cut": "Price cut"})
    lift[["department", "promotion", "lift_pct", "ci_low_pct", "ci_high_pct", "rows"]].to_csv(
        OUT / "promo_lift.csv", index=False)

    for f in sorted(OUT.glob("*.csv")):
        print(f"{f.name:22s} {sum(1 for _ in open(f, encoding='utf-8')) - 1:>8,} rows")


if __name__ == "__main__":
    main()
