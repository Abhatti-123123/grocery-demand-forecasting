"""Step 4: promotion lift -- how much do display, mailer and price cuts raise units sold?

Model (product x store x week):
    log(units) = b1*on_display + b2*in_mailer + b3*on_price_cut + product-store FE + week FE + e
Fixed effects are removed by two-way demeaning (alternating projections), so each effect is
estimated *within* the same product in the same store, net of chain-wide weekly swings.
Standard errors are clustered by product.

Lift = exp(b) - 1 (percent change in units). Estimated overall and by department.
Caveat: the data only contain weeks in which an item sold, so lifts are conditional on a sale.

Outputs: reports/promo_lift.md, data/marts/promo_lift.parquet
"""
import numpy as np
import pandas as pd

from spark_utils import MARTS, REPORTS

X = ["on_display", "in_mailer", "on_price_cut"]
MIN_ROWS = 20_000  # departments with fewer rows are pooled out of the by-department table


def two_way_demean(df: pd.DataFrame, cols: list, g1: str, g2: str, iters: int = 30, tol: float = 1e-8):
    """Remove group means for two crossed factors by alternating projections."""
    out = df[cols].astype(float).copy()
    for _ in range(iters):
        before = out.to_numpy().copy()
        out -= out.groupby(df[g1]).transform("mean")
        out -= out.groupby(df[g2]).transform("mean")
        if np.abs(out.to_numpy() - before).max() < tol:
            break
    return out


def cluster_ols(y: np.ndarray, Xm: np.ndarray, clusters: np.ndarray, dof_fe: int):
    """OLS with cluster-robust (CR1) standard errors."""
    XtX_inv = np.linalg.inv(Xm.T @ Xm)
    beta = XtX_inv @ Xm.T @ y
    resid = y - Xm @ beta
    scores = pd.DataFrame(Xm * resid[:, None]).groupby(clusters).sum().to_numpy()
    meat = scores.T @ scores
    n, k, g = len(y), Xm.shape[1], scores.shape[0]
    adj = (g / (g - 1)) * ((n - 1) / max(n - k - dof_fe, 1))
    se = np.sqrt(np.diag(adj * XtX_inv @ meat @ XtX_inv))
    return beta, se


def estimate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ps"] = df["product_id"].astype(str) + "_" + df["store_id"].astype(str)
    # Singletons (a product-store seen once) carry no within-variation.
    df = df[df.groupby("ps")["week"].transform("size") > 1]
    df["y"] = np.log(df["units"])
    dm = two_way_demean(df, ["y"] + X, "ps", "week")
    dof_fe = df["ps"].nunique() + df["week"].nunique()
    beta, se = cluster_ols(dm["y"].to_numpy(), dm[X].to_numpy(), df["product_id"].to_numpy(), dof_fe)
    return pd.DataFrame({
        "term": X, "coef": beta, "se": se,
        "lift_pct": 100 * (np.exp(beta) - 1),
        "ci_low_pct": 100 * (np.exp(beta - 1.96 * se) - 1),
        "ci_high_pct": 100 * (np.exp(beta + 1.96 * se) - 1),
        "rows": len(df),
    })


def main() -> None:
    d = pd.read_parquet(MARTS / "weekly_product_store.parquet",
                        columns=["product_id", "store_id", "week", "units", "department"] + X)
    d = d[d["week"] <= 52]

    overall = estimate(d).assign(department="ALL")
    by_dept = []
    for dept, g in d.groupby("department"):
        if len(g) >= MIN_ROWS:
            by_dept.append(estimate(g).assign(department=dept))
    res = pd.concat([overall] + by_dept, ignore_index=True)
    res.to_parquet(MARTS / "promo_lift.parquet", index=False)

    name = {"on_display": "In-store display", "in_mailer": "Weekly mailer", "on_price_cut": "Price cut"}
    lines = [
        "# Promotion lift (within product-store, net of week effects)",
        "",
        f"- {int(overall['rows'].iloc[0]):,} product-store-weeks; SEs clustered by product",
        "- Lift = % change in units sold when the promotion is on, conditional on the item selling that week",
        "",
        "## Overall",
        "",
        "| Promotion | Lift | 95% CI |",
        "|---|---|---|",
    ]
    for _, r in overall.iterrows():
        lines.append(f"| {name[r.term]} | {r.lift_pct:+.1f}% | {r.ci_low_pct:+.1f}% to {r.ci_high_pct:+.1f}% |")
    lines += ["", "## By department", "", "| Department | Rows | Display | Mailer | Price cut |", "|---|---|---|---|---|"]
    piv = res[res["department"] != "ALL"].pivot(index="department", columns="term", values="lift_pct")
    rows = res[res["department"] != "ALL"].groupby("department")["rows"].first()
    for dept in rows.sort_values(ascending=False).index:
        p = piv.loc[dept]
        lines.append(f"| {dept} | {rows[dept]:,} | {p['on_display']:+.1f}% | {p['in_mailer']:+.1f}% | {p['on_price_cut']:+.1f}% |")
    (REPORTS / "promo_lift.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
