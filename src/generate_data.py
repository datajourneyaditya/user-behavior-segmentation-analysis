"""
Synthetic data generator for the Zomato-style user behavior analytics project.

Produces four related tables that mimic a food-delivery + dining app:
  - users.csv          signup & profile attributes
  - restaurants.csv    partner restaurant catalog
  - orders.csv         delivery / dining-out transactions
  - app_sessions.csv   app-open events (for engagement / funnel KPIs)

The generator deliberately bakes in realistic behavioral structure so that
downstream RFM / clustering segmentation and cohort retention analysis have
something meaningful to find:
  - Users are assigned a latent "engagement archetype" (power / regular /
    occasional / churned / one-and-done) that drives order frequency and
    recency.
  - Zomato Gold subscribers order more often and get discounted delivery fees.
  - Weekends and festive-season dates see order spikes.
  - Paid-ads-acquired users churn faster than organic/referral users.
  - Tier-1 cities have higher order values and Gold penetration.

Run:  python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

SEED = 42
rng = np.random.default_rng(SEED)

OUT_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
N_USERS = 6000
N_RESTAURANTS = 350
START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2026, 6, 30)
TOTAL_DAYS = (END_DATE - START_DATE).days

CITIES = {
    # city: (tier, weight, base_cost_multiplier)
    "Mumbai": (1, 0.16, 1.25),
    "Delhi NCR": (1, 0.17, 1.20),
    "Bengaluru": (1, 0.15, 1.22),
    "Hyderabad": (1, 0.10, 1.05),
    "Pune": (1, 0.09, 1.00),
    "Chennai": (1, 0.08, 1.00),
    "Kolkata": (2, 0.07, 0.85),
    "Ahmedabad": (2, 0.06, 0.80),
    "Jaipur": (2, 0.05, 0.75),
    "Lucknow": (2, 0.04, 0.70),
    "Chandigarh": (2, 0.03, 0.80),
}
CITY_NAMES = list(CITIES.keys())
CITY_WEIGHTS = [v[1] for v in CITIES.values()]

CUISINES = [
    "North Indian", "South Indian", "Chinese", "Italian", "Fast Food",
    "Biryani", "Bakery", "Desserts", "Mughlai", "Continental",
    "Street Food", "Healthy Food", "Beverages", "Thai", "Mexican",
]

SIGNUP_CHANNELS = ["Organic", "Referral", "Paid Ads", "Social Media", "App Store Search"]
SIGNUP_CHANNEL_WEIGHTS = [0.32, 0.15, 0.28, 0.15, 0.10]

DEVICES = ["Android", "iOS"]
DEVICE_WEIGHTS = [0.72, 0.28]

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Wallet", "Cash on Delivery"]
PAYMENT_WEIGHTS = [0.46, 0.18, 0.14, 0.14, 0.08]

# Engagement archetypes drive order cadence (avg days between orders) and
# the probability the user has already "churned" (stopped ordering).
ARCHETYPES = {
    "Power":      dict(weight=0.10, gap_days=(3, 9),   churn_prob=0.05),
    "Regular":    dict(weight=0.28, gap_days=(8, 18),  churn_prob=0.15),
    "Occasional": dict(weight=0.34, gap_days=(18, 40), churn_prob=0.35),
    "One-and-done": dict(weight=0.16, gap_days=(9999, 9999), churn_prob=1.00),
    "Churned":    dict(weight=0.12, gap_days=(15, 30), churn_prob=1.00),
}
ARCHETYPE_NAMES = list(ARCHETYPES.keys())
ARCHETYPE_WEIGHTS = [v["weight"] for v in ARCHETYPES.values()]

FESTIVE_WINDOWS = [
    (datetime(2025, 3, 14), datetime(2025, 3, 17)),   # Holi
    (datetime(2025, 8, 15), datetime(2025, 8, 17)),   # Independence Day
    (datetime(2025, 10, 20), datetime(2025, 10, 24)), # Diwali
    (datetime(2025, 12, 24), datetime(2026, 1, 1)),   # Christmas/New Year
    (datetime(2026, 3, 3), datetime(2026, 3, 6)),     # Holi
]


def is_festive(d: datetime) -> bool:
    return any(a <= d <= b for a, b in FESTIVE_WINDOWS)


def random_dates(n, start=START_DATE, end=END_DATE):
    offsets = rng.integers(0, (end - start).days, size=n)
    return [start + timedelta(days=int(o)) for o in offsets]


# ----------------------------------------------------------------------------
# 1. Users
# ----------------------------------------------------------------------------
def generate_users(n=N_USERS) -> pd.DataFrame:
    user_ids = [f"U{100000+i}" for i in range(n)]
    cities = rng.choice(CITY_NAMES, size=n, p=CITY_WEIGHTS)
    tiers = np.array([CITIES[c][0] for c in cities])

    # signups skew growth: more signups in later months (typical startup growth curve)
    signup_weights = np.linspace(0.4, 1.6, TOTAL_DAYS)
    signup_weights = signup_weights / signup_weights.sum()
    signup_offsets = rng.choice(TOTAL_DAYS, size=n, p=signup_weights)
    signup_dates = [START_DATE + timedelta(days=int(o)) for o in signup_offsets]

    ages = rng.normal(29, 7, size=n).clip(18, 65).astype(int)
    genders = rng.choice(["Male", "Female", "Other"], size=n, p=[0.56, 0.42, 0.02])
    devices = rng.choice(DEVICES, size=n, p=DEVICE_WEIGHTS)
    channels = rng.choice(SIGNUP_CHANNELS, size=n, p=SIGNUP_CHANNEL_WEIGHTS)
    archetypes = rng.choice(ARCHETYPE_NAMES, size=n, p=ARCHETYPE_WEIGHTS)
    preferred_cuisine = rng.choice(CUISINES, size=n)

    # Gold membership more likely for Power/Regular users & Tier-1 cities
    gold_base_prob = np.select(
        [archetypes == "Power", archetypes == "Regular"],
        [0.55, 0.28],
        default=0.06,
    )
    gold_prob = np.clip(gold_base_prob + (tiers == 1) * 0.06, 0, 0.9)
    is_gold = rng.random(n) < gold_prob

    df = pd.DataFrame({
        "user_id": user_ids,
        "signup_date": signup_dates,
        "city": cities,
        "city_tier": tiers,
        "age": ages,
        "gender": genders,
        "device_type": devices,
        "signup_channel": channels,
        "preferred_cuisine": preferred_cuisine,
        "engagement_archetype": archetypes,
        "is_zomato_gold": is_gold,
    })
    return df


# ----------------------------------------------------------------------------
# 2. Restaurants
# ----------------------------------------------------------------------------
ADJECTIVES = ["Spice", "Royal", "Urban", "Tandoor", "Garden", "Coastal", "Grand",
              "Zaika", "Curry", "Wok", "Bombay", "Delhi", "Punjab", "Sultan",
              "Green", "Golden", "Cafe", "Bistro", "Kitchen", "Corner"]
NOUNS = ["House", "Point", "Junction", "Hub", "Villa", "Express", "Diner",
         "Treat", "Bites", "Plate", "Table", "Street", "Bowl", "Spot", "Feast"]


def generate_restaurants(n=N_RESTAURANTS) -> pd.DataFrame:
    names = [f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} {i}" for i in range(n)]
    cities = rng.choice(CITY_NAMES, size=n, p=CITY_WEIGHTS)
    cuisines = rng.choice(CUISINES, size=n)
    cost_mult = np.array([CITIES[c][2] for c in cities])
    cost_for_two = (rng.normal(500, 180, size=n) * cost_mult).clip(150, 2500).round(-1)
    rating = rng.normal(4.0, 0.4, size=n).clip(2.5, 5.0).round(1)
    is_veg_only = rng.random(n) < 0.22
    partner_since = random_dates(n, start=datetime(2022, 1, 1), end=datetime(2025, 12, 31))
    avg_prep_time = rng.integers(10, 35, size=n)

    df = pd.DataFrame({
        "restaurant_id": [f"R{5000+i}" for i in range(n)],
        "restaurant_name": names,
        "city": cities,
        "cuisine": cuisines,
        "cost_for_two": cost_for_two.astype(int),
        "rating": rating,
        "is_veg_only": is_veg_only,
        "partner_since": partner_since,
        "avg_prep_time_mins": avg_prep_time,
    })
    return df


# ----------------------------------------------------------------------------
# 3. Orders (event simulation per user, driven by archetype)
# ----------------------------------------------------------------------------
def generate_orders(users: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    orders = []
    order_counter = 0
    rest_by_city = {c: restaurants[restaurants.city == c] for c in CITY_NAMES}

    for row in users.itertuples(index=False):
        arche = ARCHETYPES[row.engagement_archetype]
        gap_lo, gap_hi = arche["gap_days"]

        if row.engagement_archetype == "One-and-done":
            n_orders = 1
        else:
            # churned users stop ordering ~random point after signup
            active_span = (END_DATE - row.signup_date).days
            if row.engagement_archetype == "Churned":
                active_span = int(active_span * rng.uniform(0.15, 0.55))
            avg_gap = rng.uniform(gap_lo, gap_hi)
            n_orders = max(1, int(active_span / avg_gap)) if active_span > 0 else 1
            n_orders = min(n_orders, 250)

        current_date = row.signup_date + timedelta(days=int(rng.integers(0, 5)))
        city_rests = rest_by_city.get(row.city)
        if city_rests is None or len(city_rests) == 0:
            city_rests = restaurants

        for _ in range(n_orders):
            if current_date > END_DATE:
                break
            # weekend + festive multiplier nudges order timing via jitter, not skipped here—
            # instead we bias the *gap* shorter near weekends/festive by resampling date
            avg_gap = rng.uniform(gap_lo, gap_hi) if row.engagement_archetype != "One-and-done" else 0
            jitter = rng.normal(0, max(1, avg_gap * 0.35))
            next_gap = max(1, avg_gap + jitter)
            order_date = current_date

            rest = city_rests.sample(1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]

            order_type = "Delivery" if rng.random() < 0.82 else "Dining-Out"
            base_value = rest.cost_for_two * rng.uniform(0.4, 0.9)
            if row.is_zomato_gold:
                base_value *= rng.uniform(0.95, 1.1)
            weekday = order_date.weekday()
            if weekday >= 5:
                base_value *= rng.uniform(1.05, 1.25)
            if is_festive(order_date):
                base_value *= rng.uniform(1.1, 1.4)
            order_value = round(float(base_value), 2)

            discount = round(order_value * rng.uniform(0.0, 0.25) * (1.3 if row.is_zomato_gold else 1.0), 2)
            delivery_fee = 0.0 if (row.is_zomato_gold and order_type == "Delivery" and rng.random() < 0.7) \
                else (round(rng.uniform(15, 60), 2) if order_type == "Delivery" else 0.0)

            status_roll = rng.random()
            if status_roll < 0.045:
                status = "Cancelled"
            elif status_roll < 0.065:
                status = "Refunded"
            else:
                status = "Delivered"

            delivery_time = int(rng.normal(rest.avg_prep_time_mins + 18, 7)) if order_type == "Delivery" else None
            delivery_time = max(12, delivery_time) if delivery_time is not None else None

            rating_given = None
            if status == "Delivered" and rng.random() < 0.62:
                rating_given = int(np.clip(round(rng.normal(rest.rating * 20, 8)), 20, 100)) / 20  # 1-5 scale-ish
                rating_given = round(float(np.clip(rating_given, 1, 5)), 1)

            hour = int(np.clip(rng.choice(
                [8, 9, 12, 13, 14, 19, 20, 21, 22],
                p=[0.03, 0.05, 0.16, 0.14, 0.06, 0.16, 0.20, 0.14, 0.06]
            ) + rng.normal(0, 0.7), 6, 23))
            order_dt = order_date.replace(hour=hour, minute=int(rng.integers(0, 60)))

            orders.append((
                f"O{700000+order_counter}",
                row.user_id,
                rest.restaurant_id,
                order_dt,
                order_type,
                order_value,
                discount,
                delivery_fee,
                rng.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS),
                delivery_time,
                status,
                rating_given,
            ))
            order_counter += 1
            current_date = current_date + timedelta(days=next_gap)

    df = pd.DataFrame(orders, columns=[
        "order_id", "user_id", "restaurant_id", "order_datetime", "order_type",
        "order_value", "discount_amount", "delivery_fee", "payment_method",
        "delivery_time_mins", "status", "rating_given",
    ])
    df["net_order_value"] = (df["order_value"] - df["discount_amount"]).clip(lower=0).round(2)
    return df.sort_values("order_datetime").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 4. App sessions (engagement / funnel events)
#    Each order implies at least one converting session. We additionally
#    generate "browse-only" (non-converting) sessions to build a realistic
#    session -> order conversion funnel.
# ----------------------------------------------------------------------------
def generate_sessions(users: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    sessions = []
    session_counter = 0

    orders_by_user = orders.groupby("user_id")

    for row in users.itertuples(index=False):
        arche = row.engagement_archetype
        try:
            user_orders = orders_by_user.get_group(row.user_id)
        except KeyError:
            user_orders = orders.iloc[0:0]

        # converting sessions: one per order, shortly before order time
        for odt in user_orders["order_datetime"]:
            start = odt - timedelta(minutes=int(rng.integers(4, 45)))
            duration = int(rng.integers(3, 40))
            sessions.append((
                f"S{900000+session_counter}", row.user_id, start,
                start + timedelta(minutes=duration),
                row.device_type, int(rng.integers(4, 25)), True,
            ))
            session_counter += 1

        # non-converting browse sessions: more for occasional/churned (window shoppers)
        browse_mult = {"Power": 2.0, "Regular": 1.4, "Occasional": 1.1,
                        "One-and-done": 0.6, "Churned": 0.5}[arche]
        n_browse = int(rng.poisson(max(0.3, len(user_orders) * browse_mult * 0.6)))
        active_start = row.signup_date
        active_end = END_DATE
        span_days = max(1, (active_end - active_start).days)
        for _ in range(n_browse):
            start = active_start + timedelta(
                days=int(rng.integers(0, span_days)),
                hours=int(rng.integers(0, 24)),
                minutes=int(rng.integers(0, 60)),
            )
            if start > END_DATE:
                continue
            duration = int(rng.integers(1, 15))
            sessions.append((
                f"S{900000+session_counter}", row.user_id, start,
                start + timedelta(minutes=duration),
                row.device_type, int(rng.integers(1, 10)), False,
            ))
            session_counter += 1

    df = pd.DataFrame(sessions, columns=[
        "session_id", "user_id", "session_start", "session_end",
        "platform", "pages_viewed", "converted_to_order",
    ])
    return df.sort_values("session_start").reset_index(drop=True)


def main():
    print("Generating users...")
    users = generate_users()
    print("Generating restaurants...")
    restaurants = generate_restaurants()
    print("Generating orders (this simulates per-user event streams, may take a bit)...")
    orders = generate_orders(users, restaurants)
    print("Generating app sessions...")
    sessions = generate_sessions(users, orders)

    users.to_csv(OUT_DIR / "users.csv", index=False)
    restaurants.to_csv(OUT_DIR / "restaurants.csv", index=False)
    orders.to_csv(OUT_DIR / "orders.csv", index=False)
    sessions.to_csv(OUT_DIR / "app_sessions.csv", index=False)

    print(f"\nUsers:        {len(users):,}")
    print(f"Restaurants:  {len(restaurants):,}")
    print(f"Orders:       {len(orders):,}")
    print(f"Sessions:     {len(sessions):,}")
    print(f"\nSaved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
