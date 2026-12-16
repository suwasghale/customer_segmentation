"""Loading and cleaning the Online Retail transactions."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "online_retail.xlsx"


def load_raw(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read the raw Excel file exactly as published."""
    return pd.read_excel(path)


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep only genuine purchases made by identifiable customers.

    Returns the cleaned frame and a dict of how many rows each step removed,
    so the report can quote the numbers instead of hard-coding them.
    """
    log: dict[str, int] = {"raw_rows": len(raw)}
    df = raw.dropna(subset=["CustomerID"])
    log["no_customer_id"] = log["raw_rows"] - len(df)

    n = len(df)
    df = df.drop_duplicates()
    log["duplicates"] = n - len(df)

    n = len(df)
    df = df[~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")]
    log["cancellations"] = n - len(df)

    n = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    log["non_positive_qty_or_price"] = n - len(df)

    df = df.assign(
        CustomerID=df["CustomerID"].astype("int64"),
        InvoiceNo=df["InvoiceNo"].astype(str),
        TotalPrice=df["Quantity"] * df["UnitPrice"],
    )
    log["clean_rows"] = len(df)
    log["customers"] = df["CustomerID"].nunique()
    return df.reset_index(drop=True), log
