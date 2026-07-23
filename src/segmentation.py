"""
User segmentation module for the Zomato user-behavior analytics project.

Two complementary approaches, both persisted to data/processed/:

1. RFM segmentation (rule-based, business-interpretable)
   Recency (days since last order), Frequency (order count),
   Monetary (total spend) -> quintile scores (1-5) -> named segments
   (Champions, Loyal Customers, At Risk, Hibernating, New Customers, ...).
   This is the industry-standard approach for lifecycle marketing.

2. K-Means behavioral clustering (data-driven)
   Clusters users on standardized RFM + engagement features (session
   frequency, conversion rate, Gold membership, AOV) to surface behavioral
   personas that a rule-based RFM grid can miss. Cluster count chosen via
   silhouette score.

Run standalone: python src/segmentation.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROC_DIR = DATA_DIR / "processed"
PROC_DIR.mkdir(exist_ok=True)


def load_data():
    users = pd.read_csv(DATA_DIR / "users.csv", parse_dates=["signup_date"])
    orders = pd.read_csv(DATA_DIR / "orders.csv", parse_dates=["order_datetime"])
    sessions = pd.read_csv(DATA_DIR / "app_sessions.csv", parse_dates=["session_start"])
    return users, orders, sessions


# ----------------------------------------------------------------------------
# RFM
# ----------------------------------------------------------------------------
def build_rfm_table(users: pd.DataFrame, orders: pd.DataFrame, as_of=None) -> pd.DataFrame:
    delivered = orders[orders["status"] == "Delivered"]
    as_of = pd.Timestamp(as_of) if as_of else delivered["order_datetime"].max()

    agg = delivered.groupby("user_id").agg(
        last_order_at=("order_datetime", "max"),
        frequency=("order_id", "count"),
        monetary=("order_value", "sum"),
    )
    agg["recency_days"] = (as_of - agg["last_order_at"]).dt.days

    rfm = users[["user_id"]].merge(agg, on="user_id", how="left")
    # users with zero orders: treat as maximally recent-absent
    rfm["frequency"] = rfm["frequency"].fillna(0).astype(int)
    rfm["monetary"] = rfm["monetary"].fillna(0).round(2)
    max_recency = int(rfm["recency_days"].max(skipna=True) or 0) + 30
    rfm["recency_days"] = rfm["recency_days"].fillna(max_recency).astype(int)

    # Quintile scores: recency inverted (lower days = better = score 5)
    rfm["R_score"] = pd.qcut(rfm["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_score"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)
    rfm["RFM_sum"] = rfm[["R_score", "F_score", "M_score"]].sum(axis=1)

    rfm["segment"] = rfm.apply(_rfm_segment, axis=1)
    return rfm


def _rfm_segment(row) -> str:
    r, f, m = row["R_score"], row["F_score"], row["M_score"]
    if row["frequency"] == 0:
        return "Never Ordered"
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 3 and m >= 3:
        return "Loyal Customers"
    if r >= 4 and f <= 2:
        return "New Customers"
    if r == 3 and f <= 2:
        return "Potential Loyalists"
    if r <= 2 and f >= 4 and m >= 4:
        return "At Risk"
    if r <= 2 and f >= 3:
        return "Hibernating"
    if r <= 2 and f <= 2 and m <= 2:
        return "Lost"
    return "Need Attention"


SEGMENT_ORDER = [
    "Champions", "Loyal Customers", "Potential Loyalists", "New Customers",
    "Need Attention", "At Risk", "Hibernating", "Lost", "Never Ordered",
]


# ----------------------------------------------------------------------------
# K-Means behavioral clustering
# ----------------------------------------------------------------------------
def build_cluster_features(users: pd.DataFrame, rfm: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    sess_agg = sessions.groupby("user_id").agg(
        total_sessions=("session_id", "count"),
        conv_sessions=("converted_to_order", "sum"),
    )
    sess_agg["conversion_rate"] = (sess_agg["conv_sessions"] / sess_agg["total_sessions"]).fillna(0)

    feat = users[["user_id", "is_zomato_gold", "city_tier"]].merge(
        rfm[["user_id", "recency_days", "frequency", "monetary"]], on="user_id", how="left"
    ).merge(sess_agg[["total_sessions", "conversion_rate"]], on="user_id", how="left")

    feat["total_sessions"] = feat["total_sessions"].fillna(0)
    feat["conversion_rate"] = feat["conversion_rate"].fillna(0)
    feat["avg_order_value"] = np.where(feat["frequency"] > 0, feat["monetary"] / feat["frequency"], 0)
    feat["is_zomato_gold"] = feat["is_zomato_gold"].astype(int)
    return feat


CLUSTER_FEATURE_COLS = [
    "recency_days", "frequency", "monetary", "avg_order_value",
    "total_sessions", "conversion_rate", "is_zomato_gold",
]


def run_kmeans(feat: pd.DataFrame, k_range=range(3, 8), random_state=42):
    X = feat[CLUSTER_FEATURE_COLS].values
    Xs = StandardScaler().fit_transform(X)

    best_k, best_score, best_model = None, -1, None
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(Xs)
        score = silhouette_score(Xs, labels)
        scores[k] = round(score, 4)
        if score > best_score:
            best_k, best_score, best_model = k, score, km

    labels = best_model.predict(Xs)
    feat = feat.copy()
    feat["cluster"] = labels
    return feat, best_k, scores


def label_clusters(feat: pd.DataFrame) -> pd.DataFrame:
    """Assign a human-readable persona name to each cluster based on its
    centroid profile, using fixed behavioral thresholds (not per-cluster
    rank) so labels stay semantically meaningful and comparable run-to-run.
    A cluster's Gold-membership rate is appended as a suffix, which is what
    ultimately keeps otherwise-similar clusters distinguishable."""
    profile = feat.groupby("cluster")[CLUSTER_FEATURE_COLS].mean()

    FREQ_LOW, FREQ_HIGH = 3, 15
    RECENCY_RECENT, RECENCY_CHURNED = 60, 150

    names = {}
    for cid in profile.index:
        freq, recency, gold = profile.loc[cid, ["frequency", "recency_days", "is_zomato_gold"]]
        if freq < FREQ_LOW and recency > RECENCY_CHURNED:
            base = "Disengaged / Churn Risk"
        elif freq < FREQ_LOW and recency > RECENCY_RECENT:
            base = "Occasional / Cooling Off"
        elif freq < FREQ_LOW:
            base = "New / Trial Users"
        elif freq >= FREQ_HIGH and recency <= RECENCY_RECENT:
            base = "VIP Power Users"
        elif recency > RECENCY_RECENT:
            base = "Lapsing Regulars"
        else:
            base = "Loyal Regulars"
        if gold >= 0.5:
            base += " (Gold)"
        names[cid] = base

    # Safety net: disambiguate any residual collisions with an ASCII suffix.
    seen = {}
    for cid in profile.index:
        base = names[cid]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            names[cid] = f"{base} (Group {seen[base]})"

    feat = feat.copy()
    feat["cluster_persona"] = feat["cluster"].map(names)
    return feat, profile.reset_index()


def main():
    print("Loading data...")
    users, orders, sessions = load_data()

    print("Building RFM table...")
    rfm = build_rfm_table(users, orders)
    rfm_full = users.merge(rfm.drop(columns=["user_id"]).assign(user_id=rfm["user_id"]), on="user_id")
    rfm_full.to_csv(PROC_DIR / "rfm_segments.csv", index=False)

    seg_summary = rfm.groupby("segment").agg(
        users=("user_id", "count"),
        avg_recency=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).round(1).reindex(SEGMENT_ORDER).dropna(how="all").reset_index()
    seg_summary.to_csv(PROC_DIR / "rfm_segment_summary.csv", index=False)
    print(seg_summary)

    print("\nBuilding clustering features & running K-Means...")
    feat = build_cluster_features(users, rfm, sessions)
    feat, best_k, scores = run_kmeans(feat)
    feat, profile = label_clusters(feat)
    print(f"Silhouette scores by k: {scores}")
    print(f"Chosen k = {best_k}")

    cluster_full = users.merge(feat[["user_id", "cluster", "cluster_persona"] + CLUSTER_FEATURE_COLS[:0]],
                                on="user_id")
    cluster_full = cluster_full.merge(feat[["user_id"] + CLUSTER_FEATURE_COLS], on="user_id")
    cluster_full.to_csv(PROC_DIR / "kmeans_clusters.csv", index=False)

    profile.to_csv(PROC_DIR / "kmeans_cluster_profile.csv", index=False)

    persona_counts = feat.groupby("cluster_persona")["user_id"].count().sort_values(ascending=False)
    print("\nCluster personas:")
    print(persona_counts)

    print(f"\nSaved segmentation outputs to: {PROC_DIR}")


if __name__ == "__main__":
    main()
