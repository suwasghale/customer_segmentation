"""Figures used in the README and report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .rfm import RFM_COLS

sns.set_theme(style="whitegrid")


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def rfm_distributions(rfm: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for j, c in enumerate(RFM_COLS):
        sns.histplot(rfm[c], bins=40, ax=ax[0, j], color="#4C78A8")
        ax[0, j].set_title(f"{c} (skew {rfm[c].skew():.1f})")
        t = np.log1p(rfm[c])
        sns.histplot(t, bins=40, ax=ax[1, j], color="#59A14F")
        ax[1, j].set_title(f"log1p {c} (skew {t.skew():.1f})")
    _save(fig, path)


def model_selection(scan: pd.DataFrame, chosen_k: int, path: Path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, col, title in zip(
        ax, ["inertia", "silhouette", "stability_ari"],
        ["Elbow (inertia)", "Silhouette (higher = better)", "Bootstrap stability (ARI)"],
    ):
        a.plot(scan["k"], scan[col], marker="o")
        a.axvline(chosen_k, color="red", ls="--", lw=1)
        a.set_title(title)
        a.set_xlabel("k")
    _save(fig, path)


def segment_scatter(seg: pd.DataFrame, path: Path):
    order = seg.groupby("Segment")["Monetary"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for a, (x, y) in zip(ax, [("Recency", "Monetary"), ("Frequency", "Monetary")]):
        sns.scatterplot(data=seg, x=x, y=y, hue="Segment", hue_order=order,
                        palette="Set2", s=18, alpha=0.7, ax=a)
        a.set_yscale("log")
        if x == "Frequency":
            a.set_xscale("log")
        a.set_title(f"{x} vs {y} (log axes where shown)")
    _save(fig, path)


def segment_profiles(seg: pd.DataFrame, path: Path):
    """Snake plot: mean z-score of log RFM per segment."""
    z = np.log1p(seg[RFM_COLS])
    z = (z - z.mean()) / z.std()
    z["Segment"] = seg["Segment"]
    m = z.groupby("Segment").mean()
    m = m.loc[seg.groupby("Segment")["Monetary"].mean().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, row in m.iterrows():
        ax.plot(RFM_COLS, row.values, marker="o", lw=2, label=name)
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set_ylabel("Mean standardised log value")
    ax.set_title("Segment profiles (0 = average customer)")
    ax.legend()
    _save(fig, path)
