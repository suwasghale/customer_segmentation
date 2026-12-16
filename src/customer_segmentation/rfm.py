"""RFM feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

RFM_COLS = ["Recency", "Frequency", "Monetary"]


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: days since last order, number of orders, total spend.

    Recency is measured from the day after the last invoice in the data, so the
    most recent buyer has Recency = 1 (never 0).
    """
    snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    g = df.groupby("CustomerID")
    rfm = pd.DataFrame(
        {
            "Recency": (snapshot - g["InvoiceDate"].max()).dt.days,
            "Frequency": g["InvoiceNo"].nunique(),
            "Monetary": g["TotalPrice"].sum(),
        }
    )
    return rfm


def log_transform(rfm: pd.DataFrame) -> pd.DataFrame:
    """log1p each RFM column. All three are right-skewed with a long tail, so
    this lets big customers stay in the data without dominating distances."""
    return np.log1p(rfm[RFM_COLS])
