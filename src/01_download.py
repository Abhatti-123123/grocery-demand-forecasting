"""Step 1: download the dunnhumby Complete Journey tables and save them as raw Parquet.

Source: completejourney_py (Python port of the `completejourney` R package).
Output: data/raw/<table>.parquet, plus a row-count summary printed to the console.
"""
from pathlib import Path

import pandas as pd
from completejourney_py import get_data

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    tables = get_data()  # dict: table name -> pandas DataFrame

    summary = []
    for name, df in tables.items():
        out = RAW / f"{name}.parquet"
        # Spark 3.5 cannot read nanosecond timestamps, so store them at microsecond precision.
        df.to_parquet(out, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
        summary.append({"table": name, "rows": len(df), "cols": df.shape[1], "file": out.name})

    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
