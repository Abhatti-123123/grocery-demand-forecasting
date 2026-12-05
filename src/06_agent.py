"""Step 6: Agentic AI analyst -- ask business questions in plain English.

A Claude agent (Anthropic Messages API, manual tool-use loop) answers questions such as
  "Which departments respond most to mailers, and how sure are we?"
  "Which 5 categories had the worst forecast error, and was a promotion running?"
by deciding which tools to call, running them on the project's data, and writing an answer
that cites the numbers it pulled.

Tools (all read-only, run locally with DuckDB over the Parquet marts):
  run_sql              - SELECT queries over the four tables below (max 50 rows returned)
  get_forecast_accuracy- WAPE / MAE / RMSE by model, optionally for one department or category
  get_promo_lift       - estimated lift % (95% CI) for display / mailer / price cut by department

Tables: weekly_category, weekly_product_store, forecast_predictions, promo_lift

Usage:
  python 06_agent.py "Which department responds most to price cuts?"
  python 06_agent.py --check          # run every tool locally, no API call
Credentials: ANTHROPIC_API_KEY (or an `ant auth login` profile). Never hard-code a key.
"""
import json
import re
import sys

import duckdb

from spark_utils import MARTS

MODEL = "claude-opus-5-5"
MAX_STEPS = 12
MAX_ROWS = 50
TABLES = ["weekly_category", "weekly_product_store", "forecast_predictions", "promo_lift"]
MODEL_COLS = {"lag1": "Naive (last week)", "ma4": "4-week average", "baseline": "Median-growth baseline",
              "promo_model": "Median growth + promo surprise", "ma4_promo": "4-week average + promo surprise",
              "gbm": "Gradient boosting"}

SYSTEM = """You are a retail analytics assistant for a grocery chain (dunnhumby Complete Journey data,
2017, 53 weeks, 2,469 households, 1.47M transactions). Answer the user's business question by calling
tools to pull numbers, then give a short answer (under 200 words) for a merchandising manager:
lead with the answer, cite the specific figures you retrieved, and state limits (e.g. confidence
intervals, lifts are conditional on an item selling that week). Never invent numbers you did not
retrieve. If a question cannot be answered from these tables, say so.

Tables (DuckDB SQL):
- weekly_category(department, product_category, week, units, sales, share_on_display,
  share_in_mailer, share_price_cut, products_sold)
- weekly_product_store(product_id, store_id, week, units, sales, retail_discount, coupon_discount,
  households, on_display, in_mailer, on_price_cut, has_coupon, department, product_category, brand)
  -- 1.3M rows, always aggregate or filter
- forecast_predictions(department, product_category, week, units, lag1, ma4, baseline, promo_model,
  ma4_promo, gbm)  -- walk-forward forecasts for weeks 27-52; units = actual
- promo_lift(term, coef, se, lift_pct, ci_low_pct, ci_high_pct, rows, department)
  -- term in (on_display, in_mailer, on_price_cut); department 'ALL' = whole store"""

TOOLS = [
    {
        "name": "run_sql",
        "description": "Run one read-only DuckDB SELECT query over the project tables. Returns up to 50 rows "
                       "as JSON. Use for anything the other tools don't cover.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                         "required": ["query"], "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "get_forecast_accuracy",
        "description": "Forecast accuracy (WAPE, MAE, RMSE) of every model on the walk-forward test "
                       "(weeks 27-52). Optionally filter to one department or one product category.",
        "input_schema": {"type": "object", "properties": {
            "department": {"type": ["string", "null"]},
            "product_category": {"type": ["string", "null"]}},
            "required": ["department", "product_category"], "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "get_promo_lift",
        "description": "Estimated % lift in units from in-store display, weekly mailer and price cuts "
                       "(fixed-effects regression, 95% CI). department=null returns all departments.",
        "input_schema": {"type": "object", "properties": {"department": {"type": ["string", "null"]}},
                         "required": ["department"], "additionalProperties": False},
        "strict": True,
    },
]


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for t in TABLES:
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{(MARTS / f'{t}.parquet').as_posix()}')")
    return con


def to_json(df) -> str:
    total = len(df)
    df = df.head(MAX_ROWS)
    out = {"rows_returned": len(df), "rows_total": total, "data": json.loads(df.to_json(orient="records"))}
    return json.dumps(out, default=str)


def run_sql(con, query: str) -> str:
    q = query.strip().rstrip(";")
    if not re.match(r"(?is)^\s*(select|with)\b", q) or ";" in q or re.search(
            r"(?i)\b(insert|update|delete|drop|create|alter|copy|attach|install|load|pragma|export)\b", q):
        raise ValueError("Only a single read-only SELECT/WITH query is allowed.")
    return to_json(con.execute(q).df())


def get_forecast_accuracy(con, department=None, product_category=None) -> str:
    where, params = [], []
    if department:
        where.append("upper(department) = upper(?)"); params.append(department)
    if product_category:
        where.append("upper(product_category) = upper(?)"); params.append(product_category)
    w = ("WHERE " + " AND ".join(where)) if where else ""
    parts = [f"""SELECT '{label}' AS model,
                 sum(abs(units - {c})) / sum(units) AS wape,
                 avg(abs(units - {c})) AS mae,
                 sqrt(avg(power(units - {c}, 2))) AS rmse,
                 count(*) AS forecasts
               FROM forecast_predictions {w}""" for c, label in MODEL_COLS.items()]
    sql = " UNION ALL ".join(parts) + " ORDER BY wape"
    df = con.execute(sql, params * len(MODEL_COLS)).df()
    if df["forecasts"].iloc[0] == 0:
        raise ValueError("No forecasts match that filter; check the department/category name with run_sql.")
    return to_json(df)


def get_promo_lift(con, department=None) -> str:
    sql = "SELECT department, term, lift_pct, ci_low_pct, ci_high_pct, rows FROM promo_lift"
    if department:
        df = con.execute(sql + " WHERE upper(department) = upper(?)", [department]).df()
    else:
        df = con.execute(sql).df()
    if df.empty:
        raise ValueError("No lift estimate for that department (small departments are not estimated).")
    return to_json(df)


def execute_tool(con, name: str, args: dict) -> str:
    if name == "run_sql":
        return run_sql(con, args["query"])
    if name == "get_forecast_accuracy":
        return get_forecast_accuracy(con, args.get("department"), args.get("product_category"))
    if name == "get_promo_lift":
        return get_promo_lift(con, args.get("department"))
    raise ValueError(f"Unknown tool {name}")


def ask(question: str) -> str:
    import anthropic

    client = anthropic.Anthropic()
    con = connect()
    messages = [{"role": "user", "content": question}]

    for step in range(MAX_STEPS):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            return "The model declined this request."
        if response.stop_reason == "max_tokens":
            return "Stopped: response hit the token limit."

        messages.append({"role": "assistant", "content": response.content})
        calls = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not calls:
            return "\n".join(b.text for b in response.content if b.type == "text")

        results = []
        for call in calls:
            print(f"  [step {step + 1}] {call.name}({json.dumps(call.input)[:160]})", file=sys.stderr)
            try:
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": execute_tool(con, call.name, call.input)})
            except Exception as e:  # report tool errors back to the model so it can correct itself
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})

    return f"Stopped after {MAX_STEPS} tool steps without a final answer."


def check() -> None:
    """Exercise every tool locally (no API call)."""
    con = connect()
    print(get_promo_lift(con, "MEAT")[:300])
    print(get_forecast_accuracy(con, "PRODUCE")[:300])
    print(run_sql(con, "SELECT department, round(sum(sales)) AS sales FROM weekly_category "
                       "GROUP BY 1 ORDER BY 2 DESC LIMIT 3"))
    try:
        run_sql(con, "DROP VIEW promo_lift")
    except ValueError as e:
        print("blocked write:", e)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--check":
        check()
    else:
        print(ask(" ".join(sys.argv[1:])))
