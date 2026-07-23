"""
KPI computation module for the Zomato user-behavior analytics project.

Loads the raw generated tables (data/*.csv) and produces a set of
analysis-ready summary tables under data/processed/, covering:

  Revenue / Growth
    - Daily & monthly GMV, net revenue, order count, AOV
    - New vs. returning user split, MoM user growth

  Engagement / Funnel
    - Daily sessions, session -> order conversion rate
    - DAU / MAU proxy and stickiness (DAU/MAU)

  Retention / Cohorts
    - Monthly acquisition-cohort retention matrix + blended retention curve
    - Month-over-month active-user retention rate
    - Repeat purchase rate, churn rate (no order in trailing 60 days)
    - Churn rate broken down by city / signup channel / any user dimension

  Delivery Ops / Quality
    - Avg delivery time, cancellation & refund rate, avg rating by cuisine/city

All functions take/return pandas DataFrames so they can be reused directly
by the Streamlit dashboard (dashboard/app.py) without re-reading CSVs.

Run standalone:  python src/kpi_analysis.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROC_DIR = DATA_DIR / "processed"
PROC_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_data(data_dir: Path = DATA_DIR):
    users = pd.read_csv(data_dir / "users.csv", parse_dates=["signup_date"])
    restaurants = pd.read_csv(data_dir / "restaurants.csv", parse_dates=["partner_since"])
    orders = pd.read_csv(data_dir / "orders.csv", parse_dates=["order_datetime"])
    sessions = pd.read_csv(data_dir / "app_sessions.csv", parse_dates=["session_start", "session_end"])

    orders["order_date"] = orders["order_datetime"].dt.date.astype("datetime64[ns]")
    orders["order_month"] = orders["order_datetime"].dt.to_period("M").dt.to_timestamp()
    sessions["session_date"] = sessions["session_start"].dt.date.astype("datetime64[ns]")
    users["signup_month"] = users["signup_date"].dt.to_period("M").dt.to_timestamp()

    return users, restaurants, orders, sessions


DELIVERED = lambda df: df[df["status"] == "Delivered"]


# ----------------------------------------------------------------------------
# Revenue / Growth KPIs
# ----------------------------------------------------------------------------
def revenue_daily(orders: pd.DataFrame) -> pd.DataFrame:
    d = DELIVERED(orders)
    out = d.groupby("order_date").agg(
        gmv=("order_value", "sum"),
        net_revenue=("net_order_value", "sum"),
        orders=("order_id", "count"),
    ).reset_index()
    out["aov"] = (out["gmv"] / out["orders"]).round(2)
    return out.sort_values("order_date")


def revenue_monthly(orders: pd.DataFrame) -> pd.DataFrame:
    d = DELIVERED(orders)
    out = d.groupby("order_month").agg(
        gmv=("order_value", "sum"),
        net_revenue=("net_order_value", "sum"),
        discount_given=("discount_amount", "sum"),
        orders=("order_id", "count"),
        unique_customers=("user_id", "nunique"),
    ).reset_index()
    out["aov"] = (out["gmv"] / out["orders"]).round(2)
    out["take_rate_pct"] = (out["net_revenue"] / out["gmv"] * 100).round(1)
    out["mom_gmv_growth_pct"] = (out["gmv"].pct_change() * 100).round(1)
    return out.sort_values("order_month")


def user_growth_monthly(users: pd.DataFrame) -> pd.DataFrame:
    out = users.groupby("signup_month").size().reset_index(name="new_users")
    out = out.sort_values("signup_month")
    out["cumulative_users"] = out["new_users"].cumsum()
    out["mom_growth_pct"] = (out["new_users"].pct_change() * 100).round(1)
    return out


def new_vs_returning_monthly(orders: pd.DataFrame) -> pd.DataFrame:
    d = DELIVERED(orders).sort_values("order_datetime")
    first_order_month = d.groupby("user_id")["order_month"].min().rename("first_order_month")
    d = d.join(first_order_month, on="user_id")
    d["user_status"] = np.where(d["order_month"] == d["first_order_month"], "New", "Returning")
    out = d.groupby(["order_month", "user_status"]).agg(
        orders=("order_id", "count"),
        gmv=("order_value", "sum"),
    ).reset_index()
    return out


# ----------------------------------------------------------------------------
# Engagement / Funnel KPIs
# ----------------------------------------------------------------------------
def engagement_daily(sessions: pd.DataFrame) -> pd.DataFrame:
    out = sessions.groupby("session_date").agg(
        sessions=("session_id", "count"),
        converting_sessions=("converted_to_order", "sum"),
        dau=("user_id", "nunique"),
    ).reset_index()
    out["conversion_rate_pct"] = (out["converting_sessions"] / out["sessions"] * 100).round(1)
    return out.sort_values("session_date")


def stickiness_monthly(sessions: pd.DataFrame) -> pd.DataFrame:
    s = sessions.copy()
    s["month"] = s["session_start"].dt.to_period("M").dt.to_timestamp()
    mau = s.groupby("month")["user_id"].nunique().rename("mau")
    dau_avg = s.groupby(["month", "session_date"])["user_id"].nunique().groupby("month").mean().rename("avg_dau")
    out = pd.concat([mau, dau_avg], axis=1).reset_index()
    out["stickiness_pct"] = (out["avg_dau"] / out["mau"] * 100).round(1)
    return out.sort_values("month")


def funnel_summary(users: pd.DataFrame, sessions: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    total_users = len(users)
    users_with_session = sessions["user_id"].nunique()
    users_with_order = DELIVERED(orders)["user_id"].nunique()
    users_repeat = (DELIVERED(orders).groupby("user_id").size() >= 2).sum()

    stages = ["Signed Up", "Opened App", "Placed 1st Order", "Repeat Customer (2+)"]
    counts = [total_users, users_with_session, users_with_order, users_repeat]
    out = pd.DataFrame({"stage": stages, "users": counts})
    out["pct_of_signups"] = (out["users"] / total_users * 100).round(1)
    return out


# ----------------------------------------------------------------------------
# Retention / Cohorts
# ----------------------------------------------------------------------------
def cohort_retention(users: pd.DataFrame, orders: pd.DataFrame, n_periods: int = 9) -> pd.DataFrame:
    d = DELIVERED(orders).merge(users[["user_id", "signup_month"]], on="user_id", how="left")
    d["period_index"] = (
        (d["order_month"].dt.year - d["signup_month"].dt.year) * 12
        + (d["order_month"].dt.month - d["signup_month"].dt.month)
    )
    d = d[(d["period_index"] >= 0) & (d["period_index"] < n_periods)]

    cohort_sizes = users.groupby("signup_month")["user_id"].nunique()
    active = d.groupby(["signup_month", "period_index"])["user_id"].nunique().reset_index(name="active_users")
    active = active.merge(cohort_sizes.rename("cohort_size"), on="signup_month")
    active["retention_pct"] = (active["active_users"] / active["cohort_size"] * 100).round(1)

    matrix = active.pivot(index="signup_month", columns="period_index", values="retention_pct")
    matrix.insert(0, "cohort_size", cohort_sizes)
    return matrix.reset_index()


def churn_snapshot(orders: pd.DataFrame, as_of=None, churn_window_days: int = 60) -> pd.DataFrame:
    d = DELIVERED(orders)
    as_of = pd.Timestamp(as_of) if as_of else d["order_datetime"].max()
    last_order = d.groupby("user_id")["order_datetime"].max().rename("last_order_at")
    days_since = (as_of - last_order).dt.days.rename("days_since_last_order")
    status = np.where(days_since > churn_window_days, "Churned", "Active")
    out = pd.DataFrame({"days_since_last_order": days_since, "status": status}).reset_index()
    return out


def repeat_purchase_rate(orders: pd.DataFrame) -> float:
    d = DELIVERED(orders)
    per_user = d.groupby("user_id").size()
    return round((per_user >= 2).mean() * 100, 1)


def retention_curve(users: pd.DataFrame, orders: pd.DataFrame, n_periods: int = 9) -> pd.DataFrame:
    """Blended retention curve: cohort-size-weighted avg retention % per
    month-since-signup, collapsing the cohort matrix into a single line."""
    cohort = cohort_retention(users, orders, n_periods=n_periods)
    period_cols = [c for c in cohort.columns if isinstance(c, int)]
    rows = []
    for p in period_cols:
        valid = cohort[["cohort_size", p]].dropna()
        if valid.empty or valid["cohort_size"].sum() == 0:
            continue
        weighted_pct = (valid[p] * valid["cohort_size"]).sum() / valid["cohort_size"].sum()
        rows.append({
            "period_index": p,
            "avg_retention_pct": round(weighted_pct, 1),
            "cohorts_included": len(valid),
        })
    return pd.DataFrame(rows).sort_values("period_index")


def monthly_active_retention(orders: pd.DataFrame) -> pd.DataFrame:
    """Month-over-month retention: of the users active in month t-1, what %
    placed >=1 order again in month t. Independent of signup cohort — reflects
    overall platform stickiness trend over time."""
    d = DELIVERED(orders)
    active_by_month = d.groupby("order_month")["user_id"].apply(set).sort_index()
    months = active_by_month.index.tolist()

    rows = []
    for i in range(1, len(months)):
        prev_users = active_by_month.iloc[i - 1]
        curr_users = active_by_month.iloc[i]
        retained = len(prev_users & curr_users)
        rows.append({
            "month": months[i],
            "prior_active_users": len(prev_users),
            "retained_users": retained,
            "new_or_reactivated_users": len(curr_users) - retained,
            "retention_rate_pct": round(retained / len(prev_users) * 100, 1) if prev_users else 0.0,
        })
    return pd.DataFrame(rows)


def churn_by_dimension(users: pd.DataFrame, orders: pd.DataFrame, dimension: str,
                        as_of=None, churn_window_days: int = 60) -> pd.DataFrame:
    """Churn rate broken down by a user-level dimension (city, signup_channel,
    engagement_archetype, is_zomato_gold, ...)."""
    snap = churn_snapshot(orders, as_of=as_of, churn_window_days=churn_window_days)
    merged = snap.merge(users[["user_id", dimension]], on="user_id", how="left")
    out = merged.groupby(dimension).agg(
        users=("user_id", "count"),
        churned_users=("status", lambda s: (s == "Churned").sum()),
    ).reset_index()
    out["churn_rate_pct"] = (out["churned_users"] / out["users"] * 100).round(1)
    return out.sort_values("churn_rate_pct", ascending=False)


# ----------------------------------------------------------------------------
# Delivery Ops / Quality KPIs
# ----------------------------------------------------------------------------
def ops_summary(orders: pd.DataFrame) -> dict:
    total = len(orders)
    delivered = (orders["status"] == "Delivered").sum()
    cancelled = (orders["status"] == "Cancelled").sum()
    refunded = (orders["status"] == "Refunded").sum()
    d = DELIVERED(orders)
    return {
        "total_orders": total,
        "delivered_orders": int(delivered),
        "cancellation_rate_pct": round(cancelled / total * 100, 2),
        "refund_rate_pct": round(refunded / total * 100, 2),
        "avg_delivery_time_mins": round(d.loc[d["order_type"] == "Delivery", "delivery_time_mins"].mean(), 1),
        "avg_rating": round(d["rating_given"].mean(), 2),
    }


def cuisine_performance(orders: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    d = DELIVERED(orders).merge(restaurants[["restaurant_id", "cuisine", "city"]], on="restaurant_id")
    out = d.groupby("cuisine").agg(
        orders=("order_id", "count"),
        gmv=("order_value", "sum"),
        avg_rating=("rating_given", "mean"),
    ).reset_index()
    out["avg_rating"] = out["avg_rating"].round(2)
    out["aov"] = (out["gmv"] / out["orders"]).round(2)
    return out.sort_values("gmv", ascending=False)


def city_performance(orders: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    d = DELIVERED(orders).merge(restaurants[["restaurant_id", "city"]], on="restaurant_id")
    out = d.groupby("city").agg(
        orders=("order_id", "count"),
        gmv=("order_value", "sum"),
        avg_delivery_time=("delivery_time_mins", "mean"),
    ).reset_index()
    out["avg_delivery_time"] = out["avg_delivery_time"].round(1)
    out["aov"] = (out["gmv"] / out["orders"]).round(2)
    return out.sort_values("gmv", ascending=False)


def top_restaurants(orders: pd.DataFrame, restaurants: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    d = DELIVERED(orders).groupby("restaurant_id").agg(
        orders=("order_id", "count"),
        gmv=("order_value", "sum"),
        avg_rating=("rating_given", "mean"),
    ).reset_index()
    out = d.merge(restaurants[["restaurant_id", "restaurant_name", "city", "cuisine"]], on="restaurant_id")
    out["avg_rating"] = out["avg_rating"].round(2)
    return out.sort_values("gmv", ascending=False).head(n)


# ----------------------------------------------------------------------------
# Main: compute everything and persist for the dashboard
# ----------------------------------------------------------------------------
def main():
    print("Loading data...")
    users, restaurants, orders, sessions = load_data()

    print("Computing revenue & growth KPIs...")
    revenue_daily(orders).to_csv(PROC_DIR / "revenue_daily.csv", index=False)
    revenue_monthly(orders).to_csv(PROC_DIR / "revenue_monthly.csv", index=False)
    user_growth_monthly(users).to_csv(PROC_DIR / "user_growth_monthly.csv", index=False)
    new_vs_returning_monthly(orders).to_csv(PROC_DIR / "new_vs_returning_monthly.csv", index=False)

    print("Computing engagement & funnel KPIs...")
    engagement_daily(sessions).to_csv(PROC_DIR / "engagement_daily.csv", index=False)
    stickiness_monthly(sessions).to_csv(PROC_DIR / "stickiness_monthly.csv", index=False)
    funnel_summary(users, sessions, orders).to_csv(PROC_DIR / "funnel_summary.csv", index=False)

    print("Computing retention & cohorts...")
    cohort_retention(users, orders).to_csv(PROC_DIR / "cohort_retention.csv", index=False)
    churn_snapshot(orders).to_csv(PROC_DIR / "churn_snapshot.csv", index=False)
    retention_curve(users, orders).to_csv(PROC_DIR / "retention_curve.csv", index=False)
    monthly_active_retention(orders).to_csv(PROC_DIR / "monthly_active_retention.csv", index=False)
    churn_by_dimension(users, orders, "city").to_csv(PROC_DIR / "churn_by_city.csv", index=False)
    churn_by_dimension(users, orders, "signup_channel").to_csv(PROC_DIR / "churn_by_channel.csv", index=False)

    print("Computing ops & quality KPIs...")
    cuisine_performance(orders, restaurants).to_csv(PROC_DIR / "cuisine_performance.csv", index=False)
    city_performance(orders, restaurants).to_csv(PROC_DIR / "city_performance.csv", index=False)
    top_restaurants(orders, restaurants).to_csv(PROC_DIR / "top_restaurants.csv", index=False)

    ops = ops_summary(orders)
    ops["repeat_purchase_rate_pct"] = repeat_purchase_rate(orders)
    pd.Series(ops).to_csv(PROC_DIR / "ops_summary.csv", header=["value"])

    print("\n=== Headline KPIs ===")
    for k, v in ops.items():
        print(f"  {k}: {v}")
    print(f"\nSaved processed KPI tables to: {PROC_DIR}")


if __name__ == "__main__":
    main()
