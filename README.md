# Zomato User Behavior & Segmentation Analytics

An end-to-end analytics project for a Zomato-style food delivery & dining app:
synthetic data generation, KPI computation, RFM + K-Means user segmentation,
and an interactive Streamlit dashboard.

## Project structure

```
├── src/
│   ├── generate_data.py     # Synthetic data generator (users, restaurants, orders, sessions)
│   ├── kpi_analysis.py      # Revenue, engagement, retention & ops KPI computations
│   └── segmentation.py      # RFM scoring + K-Means behavioral clustering
├── dashboard/
│   ├── app.py                # Streamlit dashboard (4 tabs)
│   └── theme.py               # Shared Plotly theme / color system / KPI card styling
├── data/
│   ├── users.csv, restaurants.csv, orders.csv, app_sessions.csv   # raw generated data
│   └── processed/             # KPI & segmentation output tables (CSV)
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; use .venv\Scripts\activate on cmd/PowerShell
pip install -r requirements.txt
```

## Run

```bash
# 1. Generate the synthetic dataset (~60K orders, 6K users, 18 months)
python src/generate_data.py

# 2. Compute KPI tables (optional standalone — the dashboard also computes live)
python src/kpi_analysis.py

# 3. Run RFM + K-Means segmentation (optional standalone)
python src/segmentation.py

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

Open http://localhost:8501.

## Screenshots

**Executive Overview** — KPI cards, GMV trend, city GMV, new vs. returning customers, signup growth.
![Executive Overview](assets/screenshots/01_executive_overview.png)

**User Behavior** — acquisition funnel, session volume & conversion rate, DAU/MAU stickiness, device split.
![User Behavior](assets/screenshots/02_user_behavior.png)

**Segmentation** — RFM segment distribution & bubble scatter, K-Means personas.
![Segmentation](assets/screenshots/03_segmentation.png)

**Retention** — KPI cards, monthly cohort retention heatmap, blended retention curve, month-over-month active retention.
![Retention](assets/screenshots/04_retention.png)

**Restaurants & Ops** — cancellation/delivery/rating KPIs, top restaurants, cuisine performance, order status.
![Restaurants & Ops](assets/screenshots/05_restaurants_ops.png)

## Data model

Four related tables, generated with baked-in behavioral realism (engagement
archetypes, weekend/festive order spikes, Gold-membership effects, channel-driven
churn differences) so segmentation and cohort analysis have real signal to find:

| Table | Grain | Key fields |
|---|---|---|
| `users.csv` | 1 row / user | signup_date, city, city_tier, signup_channel, device_type, engagement_archetype, is_zomato_gold |
| `restaurants.csv` | 1 row / restaurant | city, cuisine, cost_for_two, rating, avg_prep_time_mins |
| `orders.csv` | 1 row / order | user_id, restaurant_id, order_datetime, order_value, discount_amount, delivery_fee, status, delivery_time_mins, rating_given |
| `app_sessions.csv` | 1 row / app open | user_id, session_start/end, platform, pages_viewed, converted_to_order |

## KPIs tracked

**Revenue & Growth** — GMV, net revenue, AOV, take rate, MoM growth, new vs.
returning customer mix, user signup growth.

**Engagement & Funnel** — daily/monthly sessions, session→order conversion
rate, DAU/MAU stickiness, signup→session→order→repeat funnel.

**Retention** — monthly cohort retention matrix, blended retention curve,
month-over-month active retention rate, 60-day churn snapshot, repeat
purchase rate, and churn-rate breakdowns by city / signup channel.

**Delivery Ops & Quality** — cancellation/refund rate, avg delivery time, avg
rating, top restaurants/cuisines/cities by GMV.

## Segmentation approach

1. **RFM (rule-based)** — Recency/Frequency/Monetary quintile scores mapped to
   9 lifecycle segments (Champions, Loyal Customers, At Risk, Hibernating,
   Lost, etc.) — the standard approach for lifecycle marketing/CRM targeting.
2. **K-Means (data-driven)** — clusters users on standardized RFM + engagement
   features (session count, conversion rate, AOV, Gold membership); cluster
   count selected by silhouette score, then labeled into personas (VIP Power
   Users, Loyal Regulars, Occasional/Cooling Off, Disengaged/Churn Risk, ...)
   using fixed behavioral thresholds so labels stay stable and interpretable.

## Dashboard

Five tabs, all driven by sidebar filters (date range, city, Zomato Gold
status, order type):

1. **📊 Executive Overview** — KPI cards, GMV trend, city GMV, new vs.
   returning customers, signup growth, payment mix.
2. **👤 User Behavior** — acquisition funnel, session volume & conversion
   rate trends, DAU/MAU stickiness, device split, channel performance.
3. **🎯 Segmentation** — RFM segment distribution & R×F bubble scatter,
   K-Means persona distribution & profile table.
4. **🔁 Retention** — KPI cards (repeat purchase rate, churn rate, active
   customers, month-1 retention), monthly cohort retention heatmap, blended
   retention curve across cohorts, month-over-month active retention trend,
   active-vs-churned snapshot, days-since-last-order distribution, and churn
   rate broken down by city / signup channel.
5. **🍽️ Restaurants & Ops** — cancellation/refund/delivery-time/rating KPIs,
   top restaurants, cuisine performance, delivery time distribution, order
   status breakdown, city-level ops table.

Charts follow a fixed, colorblind-validated categorical palette and a single
consistent Plotly theme (`dashboard/theme.py`) so the whole dashboard reads as
one system.

## Notes

- All data is synthetic (seeded, reproducible with `SEED = 42` in
  `generate_data.py`) — no real Zomato data is used.
- The dashboard recomputes KPIs live from filtered data (cached with
  `st.cache_data`) rather than only reading static pre-aggregated tables, so
  every chart responds to the sidebar filters.
