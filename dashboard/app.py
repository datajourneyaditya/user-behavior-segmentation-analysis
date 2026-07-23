"""
Zomato User Behavior & Segmentation Analytics — Streamlit dashboard.

Six tabs:
  1. Executive Overview   — GMV/revenue trend, AOV, new vs returning, city mix
  2. User Behavior        — signup->order funnel, session conversion, stickiness
  3. Segmentation         — RFM segments, K-Means personas
  4. Retention            — cohort heatmap, retention curve, churn snapshot & breakdowns
  5. A/B Testing          — simulated conversion & AOV experiments, z-test/t-test, SRM check
  6. Restaurants & Ops    — top restaurants, cuisine mix, delivery/cancellation

Run:  streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kpi_analysis import (  # noqa: E402
    load_data, revenue_daily, revenue_monthly, user_growth_monthly,
    new_vs_returning_monthly, engagement_daily, stickiness_monthly,
    funnel_summary, cohort_retention, churn_snapshot, repeat_purchase_rate,
    retention_curve, monthly_active_retention, churn_by_dimension,
    ops_summary, cuisine_performance, city_performance, top_restaurants,
    DELIVERED,
)
from segmentation import (  # noqa: E402
    build_rfm_table, build_cluster_features, run_kmeans, label_clusters,
    SEGMENT_ORDER, CLUSTER_FEATURE_COLS,
)
from ab_testing import (  # noqa: E402
    simulate_conversion_experiment, simulate_continuous_experiment,
    two_proportion_ztest, welch_ttest, srm_check, daily_metric_trend,
)
from theme import (  # noqa: E402
    CATEGORICAL, SEQUENTIAL_BLUE, STATUS, register_template,
    inject_base_css, kpi_card,
)

st.set_page_config(
    page_title="Zomato Analytics — User Behavior & Segmentation",
    page_icon="🍽️",
    layout="wide",
)
register_template()
inject_base_css()


# ----------------------------------------------------------------------------
# Data loading (cached)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading data...")
def get_raw_data():
    users, restaurants, orders, sessions = load_data(ROOT / "data")
    return users, restaurants, orders, sessions


@st.cache_data(show_spinner="Scoring RFM segments...")
def get_rfm(users, orders):
    return build_rfm_table(users, orders)


@st.cache_data(show_spinner="Running K-Means clustering...")
def get_clusters(users, rfm, sessions):
    feat = build_cluster_features(users, rfm, sessions)
    feat, best_k, scores = run_kmeans(feat)
    feat, profile = label_clusters(feat)
    return feat, profile, best_k, scores


users, restaurants, orders_all, sessions_all = get_raw_data()
rfm = get_rfm(users, orders_all)
clusters, cluster_profile, best_k, sil_scores = get_clusters(users, rfm, sessions_all)

DATA_MIN = orders_all["order_datetime"].min().date()
DATA_MAX = orders_all["order_datetime"].max().date()


# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
st.sidebar.title("🍽️ Zomato Analytics")
st.sidebar.caption("User Behavior & Segmentation")
st.sidebar.markdown("---")

date_range = st.sidebar.date_input(
    "Date range", value=(DATA_MIN, DATA_MAX), min_value=DATA_MIN, max_value=DATA_MAX,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = DATA_MIN, DATA_MAX

city_options = sorted(users["city"].unique())
city_sel = st.sidebar.multiselect("City", city_options, default=city_options)

gold_sel = st.sidebar.radio("Zomato Gold", ["All Users", "Gold Only", "Non-Gold Only"], index=0)

order_type_sel = st.sidebar.multiselect(
    "Order type", ["Delivery", "Dining-Out"], default=["Delivery", "Dining-Out"]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Data window: {DATA_MIN} to {DATA_MAX}  \n"
    f"{len(users):,} users · {len(orders_all):,} orders · {len(sessions_all):,} sessions"
)


def apply_filters(orders, sessions, users):
    u = users[users["city"].isin(city_sel)]
    if gold_sel == "Gold Only":
        u = u[u["is_zomato_gold"]]
    elif gold_sel == "Non-Gold Only":
        u = u[~u["is_zomato_gold"]]
    uid_set = set(u["user_id"])

    o = orders[
        orders["user_id"].isin(uid_set)
        & (orders["order_datetime"].dt.date >= start_date)
        & (orders["order_datetime"].dt.date <= end_date)
        & (orders["order_type"].isin(order_type_sel))
    ]
    s = sessions[
        sessions["user_id"].isin(uid_set)
        & (sessions["session_start"].dt.date >= start_date)
        & (sessions["session_start"].dt.date <= end_date)
    ]
    return o, s, u


orders, sessions, users_f = apply_filters(orders_all, sessions_all, users)

if orders.empty:
    st.warning("No orders match the current filters. Widen your date range or selections.")
    st.stop()


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_overview, tab_behavior, tab_segments, tab_retention, tab_ab, tab_ops = st.tabs(
    ["📊 Executive Overview", "👤 User Behavior", "🎯 Segmentation", "🔁 Retention",
     "🧪 A/B Testing", "🍽️ Restaurants & Ops"]
)

# ============================================================ TAB 1: OVERVIEW
with tab_overview:
    ops = ops_summary(orders)
    rev_m = revenue_monthly(orders)
    delivered = DELIVERED(orders)

    gmv = delivered["order_value"].sum()
    net_rev = delivered["net_order_value"].sum()
    aov = gmv / max(1, len(delivered))
    active_users = delivered["user_id"].nunique()
    rpr = repeat_purchase_rate(orders)

    gmv_delta = None
    if len(rev_m) >= 2 and pd.notna(rev_m["mom_gmv_growth_pct"].iloc[-1]):
        gmv_delta = rev_m["mom_gmv_growth_pct"].iloc[-1]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(kpi_card("GMV", f"₹{gmv/1e5:,.1f}L", "Gross merchandise value",
                              f"{gmv_delta:+.1f}% MoM" if gmv_delta is not None else None,
                              delta_good=(gmv_delta or 0) >= 0), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Net Revenue", f"₹{net_rev/1e5:,.1f}L", "After discounts"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Orders", f"{len(delivered):,}", "Delivered orders"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("AOV", f"₹{aov:,.0f}", "Average order value"), unsafe_allow_html=True)
    with c5:
        st.markdown(kpi_card("Active Customers", f"{active_users:,}", "Placed >=1 order"), unsafe_allow_html=True)
    with c6:
        st.markdown(kpi_card("Repeat Purchase Rate", f"{rpr:.1f}%", "Customers with 2+ orders"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([2, 1])
    with col_l:
        rd = revenue_daily(orders)
        rd["gmv_7d_avg"] = rd["gmv"].rolling(7, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rd["order_date"], y=rd["gmv"], mode="lines",
                                  line=dict(color=CATEGORICAL[0], width=1), opacity=0.35, name="Daily GMV",
                                  showlegend=True))
        fig.add_trace(go.Scatter(x=rd["order_date"], y=rd["gmv_7d_avg"], mode="lines",
                                  line=dict(color=CATEGORICAL[0], width=2.5), name="7-day avg GMV"))
        fig.update_layout(title="Daily GMV trend", height=340, yaxis_title="GMV (₹)")
        st.plotly_chart(fig, width='stretch')

    with col_r:
        cp = city_performance(orders, restaurants).head(8)
        fig = px.bar(cp, x="gmv", y="city", orientation="h", color_discrete_sequence=[CATEGORICAL[0]])
        fig.update_layout(title="GMV by city (top 8)", height=340, xaxis_title="GMV (₹)", yaxis_title="")
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig, width='stretch')

    col_l2, col_r2 = st.columns(2)
    with col_l2:
        nvr = new_vs_returning_monthly(orders)
        fig = px.bar(
            nvr, x="order_month", y="orders", color="user_status", barmode="stack",
            color_discrete_map={"New": CATEGORICAL[1], "Returning": CATEGORICAL[0]},
        )
        fig.update_layout(title="New vs. returning customer orders (monthly)", height=320,
                           xaxis_title="", yaxis_title="Orders", legend_title="")
        st.plotly_chart(fig, width='stretch')

    with col_r2:
        ug = user_growth_monthly(users_f)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ug["signup_month"], y=ug["new_users"], name="New signups",
                              marker_color=CATEGORICAL[2]))
        fig.update_layout(title="New user signups (monthly)", height=320, xaxis_title="", yaxis_title="New users")
        st.plotly_chart(fig, width='stretch')

    st.markdown("##### Payment method mix")
    pm = delivered.groupby("payment_method")["order_id"].count().reset_index(name="orders").sort_values("orders", ascending=False)
    fig = px.bar(pm, x="payment_method", y="orders", color_discrete_sequence=[CATEGORICAL[3]])
    fig.update_layout(height=280, xaxis_title="", yaxis_title="Orders")
    st.plotly_chart(fig, width='stretch')


# ============================================================ TAB 2: BEHAVIOR
with tab_behavior:
    st.markdown("##### Acquisition -> activation -> retention funnel")
    fun = funnel_summary(users_f, sessions, orders)
    fig = go.Figure(go.Funnel(
        y=fun["stage"], x=fun["users"],
        textinfo="value+percent initial",
        marker=dict(color=CATEGORICAL[:len(fun)]),
        connector=dict(line=dict(color="#c3c2b7", width=1)),
    ))
    fig.update_layout(height=340)
    st.plotly_chart(fig, width='stretch')

    col1, col2 = st.columns(2)
    with col1:
        ed = engagement_daily(sessions)
        ed["sessions_7d"] = ed["sessions"].rolling(7, min_periods=1).mean()
        ed["conv_7d"] = ed["conversion_rate_pct"].rolling(7, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ed["session_date"], y=ed["sessions_7d"], name="Sessions (7d avg)",
                                  line=dict(color=CATEGORICAL[0], width=2.5), yaxis="y1"))
        fig.update_layout(title="Daily app sessions (7-day avg)", height=320, yaxis_title="Sessions")
        st.plotly_chart(fig, width='stretch')
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ed["session_date"], y=ed["conv_7d"], name="Conversion rate (7d avg)",
                                  line=dict(color=CATEGORICAL[1], width=2.5)))
        fig.update_layout(title="Session -> order conversion rate (7-day avg)", height=320,
                           yaxis_title="Conversion rate (%)")
        st.plotly_chart(fig, width='stretch')

    col3, col4 = st.columns(2)
    with col3:
        stick = stickiness_monthly(sessions)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=stick["month"], y=stick["stickiness_pct"], mode="lines+markers",
                                  line=dict(color=CATEGORICAL[2], width=2.5), marker=dict(size=7)))
        fig.update_layout(title="Stickiness — Avg DAU / MAU (monthly)", height=320, yaxis_title="Stickiness (%)")
        st.plotly_chart(fig, width='stretch')
    with col4:
        dev = sessions.merge(users_f[["user_id", "device_type"]], on="user_id").groupby("device_type")["session_id"].count()
        dev = dev.reset_index(name="sessions")
        fig = px.pie(dev, names="device_type", values="sessions", hole=0.55,
                     color_discrete_sequence=CATEGORICAL)
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(title="Sessions by device", height=320, showlegend=False)
        st.plotly_chart(fig, width='stretch')

    st.markdown("##### Signup channel performance")
    ch = orders.merge(users_f[["user_id", "signup_channel"]], on="user_id")
    ch_delivered = DELIVERED(ch)
    ch_summary = ch_delivered.groupby("signup_channel").agg(
        orders=("order_id", "count"), gmv=("order_value", "sum"), customers=("user_id", "nunique")
    ).reset_index()
    ch_summary["aov"] = (ch_summary["gmv"] / ch_summary["orders"]).round(0)
    ch_summary = ch_summary.sort_values("gmv", ascending=False)
    fig = px.bar(ch_summary, x="signup_channel", y="gmv", color_discrete_sequence=[CATEGORICAL[4]],
                 hover_data={"customers": True, "aov": True})
    fig.update_layout(height=300, xaxis_title="", yaxis_title="GMV (₹)")
    st.plotly_chart(fig, width='stretch')


# ============================================================ TAB 3: SEGMENTS
with tab_segments:
    st.markdown("### RFM Segmentation")
    st.caption("Recency / Frequency / Monetary quintile scoring — a standard, business-interpretable lifecycle view.")

    rfm_f = rfm[rfm["user_id"].isin(users_f["user_id"])]
    seg_counts = rfm_f["segment"].value_counts().reindex(SEGMENT_ORDER).dropna().reset_index()
    seg_counts.columns = ["segment", "users"]

    col1, col2 = st.columns([1, 1.4])
    with col1:
        fig = px.bar(seg_counts, x="users", y="segment", orientation="h",
                      color_discrete_sequence=[CATEGORICAL[0]])
        fig.update_layout(title="Users by RFM segment", height=420, xaxis_title="Users", yaxis_title="")
        fig.update_yaxes(categoryorder="array", categoryarray=SEGMENT_ORDER[::-1])
        st.plotly_chart(fig, width='stretch')
    with col2:
        plot_df = rfm_f[rfm_f["frequency"] > 0]
        fig = px.scatter(
            plot_df, x="recency_days", y="frequency", size="monetary", color="segment",
            color_discrete_sequence=CATEGORICAL, category_orders={"segment": SEGMENT_ORDER},
            opacity=0.65, size_max=32,
            hover_data={"monetary": ":.0f"},
        )
        fig.update_layout(
            title="Recency vs. Frequency (bubble size = spend)", height=420,
            xaxis_title="Recency (days since last order)", yaxis_title="Frequency (orders)",
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02, title=""),
            margin=dict(r=120),
        )
        st.plotly_chart(fig, width='stretch')

    seg_summary = rfm_f.groupby("segment").agg(
        users=("user_id", "count"), avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"), avg_monetary=("monetary", "mean"),
    ).round(1).reindex(SEGMENT_ORDER).dropna(how="all")
    st.dataframe(seg_summary, width='stretch')

    st.markdown("---")
    st.markdown("### K-Means Behavioral Clusters")
    st.caption(f"Data-driven personas from standardized RFM + engagement features. "
               f"k={best_k} chosen by silhouette score ({sil_scores.get(best_k, 0):.3f}).")

    clusters_f = clusters[clusters["user_id"].isin(users_f["user_id"])]
    persona_counts = clusters_f["cluster_persona"].value_counts().reset_index()
    persona_counts.columns = ["persona", "users"]

    col3, col4 = st.columns([1, 1.4])
    with col3:
        fig = px.bar(persona_counts.sort_values("users"), x="users", y="persona", orientation="h",
                      color_discrete_sequence=[CATEGORICAL[6]])
        fig.update_layout(title="Users by behavioral persona", height=380, xaxis_title="Users", yaxis_title="")
        st.plotly_chart(fig, width='stretch')
    with col4:
        fig = px.scatter(
            clusters_f, x="recency_days", y="frequency", color="cluster_persona",
            color_discrete_sequence=CATEGORICAL, opacity=0.6, size="avg_order_value", size_max=28,
        )
        fig.update_layout(
            title="Clusters: Recency vs. Frequency", height=380,
            xaxis_title="Recency (days)", yaxis_title="Frequency (orders)",
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02, title=""),
            margin=dict(r=160),
        )
        st.plotly_chart(fig, width='stretch')

    st.markdown("##### Cluster centroid profile")
    st.dataframe(cluster_profile.round(2), width='stretch')

    st.markdown("---")
    st.caption("See the **🔁 Retention** tab for cohort retention, churn and stickiness analysis.")


# ============================================================ TAB 4: RETENTION
with tab_retention:
    rpr = repeat_purchase_rate(orders)
    churn = churn_snapshot(orders)
    churned_n = (churn["status"] == "Churned").sum()
    active_n = (churn["status"] == "Active").sum()
    churn_rate = round(churned_n / max(1, len(churn)) * 100, 1)

    rcurve = retention_curve(users_f, orders)
    m1_retention = rcurve.loc[rcurve["period_index"] == 1, "avg_retention_pct"]
    m1_retention = float(m1_retention.iloc[0]) if not m1_retention.empty else None

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Repeat Purchase Rate", f"{rpr:.1f}%", "Customers with 2+ orders"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Churn Rate", f"{churn_rate:.1f}%", "No order in trailing 60 days",
                              delta_good=churn_rate <= 30), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Active Customers", f"{active_n:,}", "Ordered within last 60 days"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("Month-1 Retention", f"{m1_retention:.1f}%" if m1_retention is not None else "N/A",
                              "Blended avg across cohorts"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Cohort Retention")
    st.caption("% of each monthly signup cohort placing >=1 order in each subsequent month since signup.")
    cohort = cohort_retention(users_f, orders)
    cohort_display = cohort.set_index(cohort["signup_month"].dt.strftime("%Y-%m")).drop(columns=["signup_month"])
    heat_data = cohort_display.drop(columns=["cohort_size"])

    text_labels = np.array([[f"{v:.0f}%" if not np.isnan(v) else "" for v in row] for row in heat_data.values])
    fig = go.Figure(data=go.Heatmap(
        z=heat_data.values, x=[f"M{c}" for c in heat_data.columns], y=heat_data.index,
        colorscale=[[i / (len(SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUE)],
        text=text_labels, texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate="Cohort %{y}<br>%{x}: %{z:.1f}%<extra></extra>",
        colorbar=dict(title="Retention %"),
    ))
    fig.update_layout(title="Monthly cohort retention (%)", height=420, xaxis_title="Months since signup",
                       yaxis_title="Signup cohort")
    st.plotly_chart(fig, width='stretch')

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rcurve["period_index"], y=rcurve["avg_retention_pct"],
                                  mode="lines+markers", line=dict(color=CATEGORICAL[0], width=2.5),
                                  marker=dict(size=8)))
        fig.update_layout(title="Blended retention curve (all cohorts)", height=340,
                           xaxis_title="Months since signup", yaxis_title="Retention (%)")
        st.plotly_chart(fig, width='stretch')
    with col2:
        mar = monthly_active_retention(orders)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mar["month"], y=mar["retention_rate_pct"], mode="lines+markers",
                                  line=dict(color=CATEGORICAL[1], width=2.5), marker=dict(size=7),
                                  name="M/M retention rate"))
        fig.update_layout(title="Month-over-month active retention", height=340,
                           xaxis_title="", yaxis_title="Retention rate (%)",
                           hovermode="x unified")
        st.plotly_chart(fig, width='stretch')

    st.markdown("---")
    st.markdown("### Churn Snapshot")
    st.caption("60-day inactivity churn definition, applied as of the latest order date in the filtered data.")

    col3, col4 = st.columns([1, 1.4])
    with col3:
        status_counts = churn["status"].value_counts().reset_index()
        status_counts.columns = ["status", "customers"]
        fig = px.pie(status_counts, names="status", values="customers", hole=0.55,
                     color="status", color_discrete_map={"Active": STATUS["good"], "Churned": STATUS["critical"]})
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(title="Active vs. churned customers", height=340, showlegend=False)
        st.plotly_chart(fig, width='stretch')
    with col4:
        fig = px.histogram(churn, x="days_since_last_order", nbins=30, color_discrete_sequence=[CATEGORICAL[3]])
        fig.add_vline(x=60, line_dash="dash", line_color=STATUS["critical"],
                      annotation_text="60-day churn threshold", annotation_position="top right")
        fig.update_layout(title="Days since last order (distribution)", height=340,
                           xaxis_title="Days since last order", yaxis_title="Customers")
        st.plotly_chart(fig, width='stretch')

    st.markdown("##### Churn rate by segment")
    col5, col6 = st.columns(2)
    with col5:
        cbc = churn_by_dimension(users_f, orders, "city").head(10)
        fig = px.bar(cbc.sort_values("churn_rate_pct"), x="churn_rate_pct", y="city", orientation="h",
                      color_discrete_sequence=[CATEGORICAL[5]], hover_data={"users": True, "churned_users": True})
        fig.update_layout(title="Churn rate by city", height=360, xaxis_title="Churn rate (%)", yaxis_title="")
        st.plotly_chart(fig, width='stretch')
    with col6:
        cbch = churn_by_dimension(users_f, orders, "signup_channel")
        fig = px.bar(cbch.sort_values("churn_rate_pct"), x="churn_rate_pct", y="signup_channel", orientation="h",
                      color_discrete_sequence=[CATEGORICAL[6]], hover_data={"users": True, "churned_users": True})
        fig.update_layout(title="Churn rate by signup channel", height=360, xaxis_title="Churn rate (%)", yaxis_title="")
        st.plotly_chart(fig, width='stretch')


# ============================================================ TAB 5: A/B TESTING
with tab_ab:
    st.caption(
        "Two illustrative experiments simulated on top of the current filtered user base "
        "(deterministic hash-based 50/50 split, independent of the orders/sessions data). "
        "Swap in real exposure/conversion logs to run this on an actual test."
    )

    experiment = st.radio(
        "Experiment", ["Checkout Flow v2 — Conversion Rate", "Promo Banner — Order Value (AOV)"],
        horizontal=True,
    )
    is_conversion = experiment.startswith("Checkout")

    if is_conversion:
        exp_df = simulate_conversion_experiment(users_f)
        result = two_proportion_ztest(exp_df)
        control_label, treatment_label = f"{result['control_rate_pct']}%", f"{result['treatment_rate_pct']}%"
        lift_label = f"{result['abs_lift_pct_pts']:+.2f} pts"
        ci_label = f"[{result['ci_low_pct_pts']:+.2f}, {result['ci_high_pct_pts']:+.2f}] pts"
        stat_label, stat_value = "Z-statistic", result["z_stat"]
        metric_col, is_binary = "converted", True
    else:
        exp_df = simulate_continuous_experiment(users_f)
        result = welch_ttest(exp_df)
        control_label, treatment_label = f"₹{result['control_mean']:.0f}", f"₹{result['treatment_mean']:.0f}"
        lift_label = f"₹{result['abs_lift']:+.2f}"
        ci_label = f"[₹{result['ci_low']:+.2f}, ₹{result['ci_high']:+.2f}]"
        stat_label, stat_value = "T-statistic", result["t_stat"]
        metric_col, is_binary = "order_value", False

    srm = srm_check(exp_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(kpi_card("Control", control_label, f"n = {result['control_n']:,}"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Treatment", treatment_label, f"n = {result['treatment_n']:,}"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Lift", lift_label, f"{result['relative_lift_pct']:+.1f}% relative"),
                     unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("95% CI of lift", ci_label, "Difference, treatment − control"),
                     unsafe_allow_html=True)
    with c5:
        sig = result["significant_95"]
        st.markdown(kpi_card("Significant? (α=0.05)", "Yes" if sig else "No",
                              f"p = {result['p_value']:.4f} · {stat_label} = {stat_value}",
                              delta_good=sig), unsafe_allow_html=True)

    if srm["srm_detected"]:
        st.error(
            f"⚠️ Sample ratio mismatch detected — observed split {srm['control_n']:,} / {srm['treatment_n']:,} "
            f"deviates from the intended 50/50 allocation (χ²={srm['chi2']}, p={srm['p_value']}). "
            "Investigate assignment/logging before trusting the result above."
        )
    else:
        st.success(
            f"✓ No sample ratio mismatch — observed split {srm['control_n']:,} / {srm['treatment_n']:,} "
            f"is consistent with the intended 50/50 allocation (χ²={srm['chi2']}, p={srm['p_value']})."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1.6])
    with col1:
        if is_binary:
            bar_df = pd.DataFrame({
                "variant": ["Control", "Treatment"],
                "value": [result["control_rate_pct"], result["treatment_rate_pct"]],
            })
            err = [
                (result["control_rate_pct"] * (100 - result["control_rate_pct"]) / result["control_n"]) ** 0.5 * 1.96,
                (result["treatment_rate_pct"] * (100 - result["treatment_rate_pct"]) / result["treatment_n"]) ** 0.5 * 1.96,
            ]
            y_title = "Conversion rate (%)"
        else:
            c_std = exp_df.loc[exp_df["variant"] == "Control", "order_value"].std()
            t_std = exp_df.loc[exp_df["variant"] == "Treatment", "order_value"].std()
            bar_df = pd.DataFrame({
                "variant": ["Control", "Treatment"],
                "value": [result["control_mean"], result["treatment_mean"]],
            })
            err = [1.96 * c_std / result["control_n"] ** 0.5, 1.96 * t_std / result["treatment_n"] ** 0.5]
            y_title = "Avg. order value (₹)"

        fig = go.Figure(go.Bar(
            x=bar_df["variant"], y=bar_df["value"],
            error_y=dict(type="data", array=err, visible=True, color=CATEGORICAL[7]),
            marker_color=[CATEGORICAL[0], CATEGORICAL[1]],
        ))
        fig.update_layout(title="Control vs. treatment (95% CI)", height=360, xaxis_title="", yaxis_title=y_title)
        st.plotly_chart(fig, width='stretch')

    with col2:
        trend = daily_metric_trend(exp_df, metric_col, is_binary)
        fig = go.Figure()
        for i, variant in enumerate(["Control", "Treatment"]):
            g = trend[trend["variant"] == variant]
            fig.add_trace(go.Scatter(x=g["exposure_day"], y=g["cumulative_metric"], mode="lines",
                                      name=variant, line=dict(color=CATEGORICAL[i], width=2.5)))
        fig.update_layout(
            title="Cumulative metric by variant (convergence over the test window)", height=360,
            xaxis_title="Day of experiment",
            yaxis_title="Cumulative conversion rate (%)" if is_binary else "Cumulative avg. order value (₹)",
        )
        st.plotly_chart(fig, width='stretch')


# ============================================================ TAB 6: OPS
with tab_ops:
    ops = ops_summary(orders)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Cancellation Rate", f"{ops['cancellation_rate_pct']}%", "Of all orders",
                              delta_good=False if ops['cancellation_rate_pct'] > 5 else True), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Refund Rate", f"{ops['refund_rate_pct']}%", "Of all orders"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Avg Delivery Time", f"{ops['avg_delivery_time_mins']} min", "Delivery orders only"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("Avg Rating", f"{ops['avg_rating']} / 5", "Rated delivered orders"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        top_r = top_restaurants(orders, restaurants, n=12)
        fig = px.bar(top_r.sort_values("gmv"), x="gmv", y="restaurant_name", orientation="h",
                      color_discrete_sequence=[CATEGORICAL[0]],
                      hover_data={"city": True, "cuisine": True, "avg_rating": True})
        fig.update_layout(title="Top 12 restaurants by GMV", height=420, xaxis_title="GMV (₹)", yaxis_title="")
        st.plotly_chart(fig, width='stretch')
    with col2:
        cui = cuisine_performance(orders, restaurants).head(10)
        fig = px.bar(cui.sort_values("gmv"), x="gmv", y="cuisine", orientation="h",
                      color_discrete_sequence=[CATEGORICAL[2]],
                      hover_data={"orders": True, "avg_rating": True, "aov": True})
        fig.update_layout(title="Top cuisines by GMV", height=420, xaxis_title="GMV (₹)", yaxis_title="")
        st.plotly_chart(fig, width='stretch')

    col3, col4 = st.columns(2)
    with col3:
        d = DELIVERED(orders)
        dtimes = d.loc[d["order_type"] == "Delivery", "delivery_time_mins"].dropna()
        fig = px.histogram(dtimes, nbins=30, color_discrete_sequence=[CATEGORICAL[0]])
        fig.update_layout(title="Delivery time distribution (minutes)", height=320,
                           xaxis_title="Delivery time (min)", yaxis_title="Orders", showlegend=False)
        st.plotly_chart(fig, width='stretch')
    with col4:
        status_counts = orders["status"].value_counts().reset_index()
        status_counts.columns = ["status", "orders"]
        color_map = {"Delivered": STATUS["good"], "Cancelled": STATUS["critical"], "Refunded": STATUS["warning"]}
        fig = px.bar(status_counts, x="status", y="orders",
                      color="status", color_discrete_map=color_map)
        fig.update_layout(title="Order status breakdown", height=320, xaxis_title="", yaxis_title="Orders",
                           showlegend=False)
        st.plotly_chart(fig, width='stretch')

    st.markdown("##### City-level operations")
    st.dataframe(city_performance(orders, restaurants), width='stretch')
