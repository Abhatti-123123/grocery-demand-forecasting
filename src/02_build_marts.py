"""Step 2: PySpark cleaning, data-quality checks and weekly marts.

Inputs : data/raw/{transactions,promotions,products,coupons}.parquet
Outputs: data/marts/weekly_product_store.parquet  (product x store x week, with promo flags)
         data/marts/weekly_category.parquet       (category x week, for forecasting + dashboard)
         reports/dq_report.md
"""
from pyspark.sql import functions as F

from spark_utils import RAW, REPORTS, get_spark, save_parquet


def main() -> None:
    spark = get_spark("build_marts")
    spark.sparkContext.setLogLevel("ERROR")

    tx = spark.read.parquet(str(RAW / "transactions.parquet"))
    promo = spark.read.parquet(str(RAW / "promotions.parquet"))
    prod = spark.read.parquet(str(RAW / "products.parquet"))
    coupons = spark.read.parquet(str(RAW / "coupons.parquet"))

    # ---------------- Data-quality checks ----------------
    dq = {}
    dq["transactions rows"] = tx.count()
    dq["zero/negative quantity rows (dropped)"] = tx.filter(F.col("quantity") <= 0).count()
    dq["negative sales rows"] = tx.filter(F.col("sales_value") < 0).count()
    dq["duplicate rows"] = dq["transactions rows"] - tx.dropDuplicates().count()
    dq["transactions with unknown product_id"] = tx.join(prod, "product_id", "left_anti").count()
    dq["products missing category"] = prod.filter(F.col("product_category").isNull()).count()
    dq["promotion rows"] = promo.count()
    dq["duplicate promotion keys (product, store, week)"] = (
        dq["promotion rows"] - promo.dropDuplicates(["product_id", "store_id", "week"]).count()
    )

    # Non-merchandise lines: fuel and coupon/misc items record pump readings or codes in
    # `quantity` (e.g. a $25 line with quantity 12,608), so they are not item demand.
    non_merch = prod.filter(
        F.col("department").isin("FUEL", "MISCELLANEOUS", "KIOSK-GAS")
        | (F.col("product_category") == "COUPON/MISC ITEMS")
    ).select("product_id")
    nm_tx = tx.join(non_merch, "product_id", "left_semi")
    dq["non-merchandise rows (fuel, coupon/misc; dropped)"] = nm_tx.count()
    dq["non-merchandise share of raw quantity"] = round(
        100 * nm_tx.agg(F.sum("quantity")).first()[0] / tx.agg(F.sum("quantity")).first()[0], 1
    )

    # ---------------- Clean ----------------
    tx_clean = tx.filter(F.col("quantity") > 0).join(non_merch, "product_id", "left_anti")

    # One promo record per product-store-week; location code "0" means not promoted.
    promo_flags = (
        promo.groupBy("product_id", "store_id", "week")
        .agg(
            F.max((F.col("display_location") != "0").cast("int")).alias("on_display"),
            F.max((F.col("mailer_location") != "0").cast("int")).alias("in_mailer"),
        )
    )
    coupon_products = coupons.select("product_id").distinct().withColumn("has_coupon", F.lit(1))

    # ---------------- Mart 1: product x store x week ----------------
    weekly_ps = (
        tx_clean.groupBy("product_id", "store_id", "week")
        .agg(
            F.sum("quantity").alias("units"),
            F.round(F.sum("sales_value"), 2).alias("sales"),
            # Discounts are stored as positive amounts in this release; abs() keeps it sign-safe.
            F.round(F.sum(F.abs("retail_disc")), 2).alias("retail_discount"),
            F.round(F.sum(F.abs("coupon_disc") + F.abs("coupon_match_disc")), 2).alias("coupon_discount"),
            F.countDistinct("household_id").alias("households"),
        )
        .join(promo_flags, ["product_id", "store_id", "week"], "left")
        .join(coupon_products, "product_id", "left")
        .fillna(0, subset=["on_display", "in_mailer", "has_coupon"])
        .join(prod.select("product_id", "department", "product_category", "brand"), "product_id", "left")
        .withColumn("on_price_cut", (F.col("retail_discount") > 0).cast("int"))
    )
    weekly_ps = weekly_ps.cache()
    out1 = save_parquet(weekly_ps, "weekly_product_store")

    # ---------------- Mart 2: category x week ----------------
    weekly_cat = (
        weekly_ps.filter(F.col("product_category").isNotNull())
        .groupBy("department", "product_category", "week")
        .agg(
            F.sum("units").alias("units"),
            F.round(F.sum("sales"), 2).alias("sales"),
            F.round(F.avg("on_display"), 4).alias("share_on_display"),
            F.round(F.avg("in_mailer"), 4).alias("share_in_mailer"),
            F.round(F.avg("on_price_cut"), 4).alias("share_price_cut"),
            F.countDistinct("product_id").alias("products_sold"),
        )
    )
    out2 = save_parquet(weekly_cat, "weekly_category")

    dq["weekly_product_store rows"] = weekly_ps.count()
    dq["weekly_category rows"] = weekly_cat.count()
    dq["weeks covered"] = weekly_ps.select("week").distinct().count()

    # ---------------- DQ report ----------------
    REPORTS.mkdir(parents=True, exist_ok=True)
    lines = ["# Data-quality report", "", "| Check | Value |", "|---|---|"]
    lines += [f"| {k} | {v:,}{'%' if 'share' in k else ''} |" for k, v in dq.items()]
    lines += ["", f"Outputs: `{out1.name}`, `{out2.name}`"]
    (REPORTS / "dq_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    spark.stop()


if __name__ == "__main__":
    main()
