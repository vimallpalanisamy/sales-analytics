"""RFM customer segmentation with K-Means (k picked by silhouette score)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE

NAMES = {
    3: ["Champions", "Core Customers", "Lapsed"],
    4: ["Champions", "Loyal", "Occasional", "Lapsed"],
    5: ["Champions", "Loyal", "Promising", "At-Risk", "Lapsed"],
}


def build_rfm(df):
    snapshot = df["order_date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id").agg(
        recency=("order_date", lambda s: (snapshot - s.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("sales", "sum"),
        profit=("profit", "sum"),
    )
    return rfm


def segment_customers(df, k_range=(3, 4, 5)):
    rfm = build_rfm(df)
    X = StandardScaler().fit_transform(
        np.column_stack([np.log1p(rfm["recency"]), np.log1p(rfm["frequency"]),
                         np.log1p(rfm["monetary"])]))
    scores = {}
    for k in k_range:
        labels = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
        scores[k] = float(silhouette_score(X, labels))
    best_k = max(scores, key=scores.get)
    rfm["cluster"] = KMeans(best_k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)

    # Rank clusters best -> worst: high frequency + monetary, low recency
    g = rfm.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
    score = g["frequency"].rank() + g["monetary"].rank() - g["recency"].rank()
    order = score.sort_values(ascending=False).index.tolist()
    mapping = {c: NAMES[best_k][i] for i, c in enumerate(order)}
    rfm["segment"] = rfm["cluster"].map(mapping)

    summary = rfm.groupby("segment").agg(
        customers=("monetary", "size"),
        avg_recency_days=("recency", "mean"),
        avg_orders=("frequency", "mean"),
        avg_spend=("monetary", "mean"),
        revenue=("monetary", "sum"),
        profit=("profit", "sum"),
    ).round(2)
    summary["revenue_share_pct"] = (summary["revenue"] / summary["revenue"].sum() * 100).round(1)
    summary = summary.reindex(NAMES[best_k])
    return rfm, summary, {"best_k": best_k, "silhouette_by_k": scores}
