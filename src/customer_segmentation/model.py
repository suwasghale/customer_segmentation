"""Clustering, model selection, stability and segment naming."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .rfm import RFM_COLS

SEED = 42


def make_pipeline(k: int) -> Pipeline:
    """log1p -> standardise -> K-means. One object, so new customers go through
    exactly the same steps as the training data."""
    return Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, validate=False)),
            ("scale", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=SEED)),
        ]
    )


def _features(pipe: Pipeline, rfm: pd.DataFrame) -> np.ndarray:
    return pipe[:-1].transform(rfm[RFM_COLS])


def scan_k(rfm: pd.DataFrame, k_range=range(2, 9), n_boot: int = 20) -> pd.DataFrame:
    """Inertia, silhouette, Davies-Bouldin and bootstrap stability for each k.

    Stability = mean Adjusted Rand Index between the full-data clustering and
    clusterings refit on bootstrap resamples (1.0 = identical every time).
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for k in k_range:
        pipe = make_pipeline(k).fit(rfm[RFM_COLS])
        X = _features(pipe, rfm)
        labels = pipe["kmeans"].labels_
        aris = []
        for _ in range(n_boot):
            idx = rng.choice(len(X), len(X))
            km = KMeans(k, n_init=5, random_state=SEED).fit(X[idx])
            aris.append(adjusted_rand_score(labels, km.predict(X)))
        rows.append(
            {
                "k": k,
                "inertia": pipe["kmeans"].inertia_,
                "silhouette": silhouette_score(X, labels),
                "davies_bouldin": davies_bouldin_score(X, labels),
                "stability_ari": float(np.mean(aris)),
            }
        )
    return pd.DataFrame(rows)


@dataclass
class Segmentation:
    pipeline: Pipeline
    rfm: pd.DataFrame  # RFM plus Cluster and Segment columns
    metrics: dict[str, float]


def fit_segments(rfm: pd.DataFrame, k: int = 4) -> Segmentation:
    pipe = make_pipeline(k).fit(rfm[RFM_COLS])
    X = _features(pipe, rfm)
    labels = pipe["kmeans"].labels_
    out = rfm.copy()
    out["Cluster"] = labels
    names = name_segments(out)
    out["Segment"] = out["Cluster"].map(names)
    metrics = {
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
    }
    return Segmentation(pipe, out, metrics)


def name_segments(df: pd.DataFrame) -> dict[int, str]:
    """Name clusters from their mean RFM instead of by arbitrary label number.

    Clusters are ranked by mean Monetary. The best is "Champions"; the one with
    the highest Recency (longest gone) among the rest is "Lost"; the others are
    named by recency: "Promising" (bought very recently, few orders), then "At risk".
    """
    prof = df.groupby("Cluster")[RFM_COLS].mean()
    order = prof["Monetary"].sort_values(ascending=False).index.tolist()
    names: dict[int, str] = {order[0]: "Champions"}
    rest = order[1:]
    if not rest:
        return names
    lost = prof.loc[rest, "Recency"].idxmax()
    names[lost] = "Lost"
    rest = [c for c in rest if c != lost]
    # remaining clusters ordered by recency: most recent first
    rest = sorted(rest, key=lambda c: prof.loc[c, "Recency"])
    labels = ["Promising", "At risk", "Other"]
    for c, lab in zip(rest, labels):
        names[c] = lab
    return names


def profile(seg_df: pd.DataFrame) -> pd.DataFrame:
    """Per-segment size, share and mean/median RFM."""
    g = seg_df.groupby("Segment")
    out = g[RFM_COLS].agg(["mean", "median"]).round(1)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out.insert(0, "Customers", g.size())
    out.insert(1, "Share_%", (g.size() / len(seg_df) * 100).round(1))
    out["Revenue_share_%"] = (g["Monetary"].sum() / seg_df["Monetary"].sum() * 100).round(1)
    return out.sort_values("Monetary_mean", ascending=False)


def predict(pipe: Pipeline, recency: float, frequency: float, monetary: float) -> int:
    new = pd.DataFrame([[recency, frequency, monetary]], columns=RFM_COLS)
    return int(pipe.predict(new)[0])
