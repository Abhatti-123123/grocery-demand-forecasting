"""Shared helpers: paths and a local SparkSession.

Windows note: Spark needs Hadoop's winutils.exe to *write* files on Windows. To avoid that
dependency, the pipeline reads Parquet with Spark, does all heavy joins/aggregations in Spark,
and writes the (much smaller) results with pandas/pyarrow via `save_parquet`.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MARTS = ROOT / "data" / "marts"
REPORTS = ROOT / "reports"


def get_spark(app: str = "grocery"):
    # Use the JDK installed inside the conda env if JAVA_HOME is not already set.
    if "JAVA_HOME" not in os.environ:
        os.environ["JAVA_HOME"] = str(Path(sys.prefix) / "Library")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def save_parquet(sdf, name: str) -> Path:
    """Collect a Spark DataFrame to pandas and write it to data/marts/<name>.parquet."""
    MARTS.mkdir(parents=True, exist_ok=True)
    out = MARTS / f"{name}.parquet"
    sdf.toPandas().to_parquet(out, index=False)
    return out
