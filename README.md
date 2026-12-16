# Customer segmentation with RFM and K-means

🇫🇷 [Version française](README.fr.md)

**Question:** can the customers of a UK online gift shop be split into groups that a marketing team could act on, using only their purchase history?

**Answer:** yes. Four segments emerge from three numbers per customer (Recency, Frequency, Monetary). The most striking result: **16% of customers (the "Champions") generate 65% of revenue**, while 38% of customers have not bought for about six months.

Final project for the *Data Science with Python* unit (SQA, SCQF level 8), Diploma in Computing and IT, 2025. Refactored in 2026 into a reusable package.

## Results (4,338 customers)

| Segment | Customers | Share | Median recency | Median orders | Median spend | Share of revenue |
|---|---|---|---|---|---|---|
| **Champions** | 699 | 16% | 8 days | 10 | £3,750 | **65%** |
| **At risk** | 1,178 | 27% | 54 days | 4 | £1,352 | 24% |
| **Promising** | 826 | 19% | 16 days | 2 | £480 | 5% |
| **Lost** | 1,635 | 38% | 173 days | 1 | £297 | 6% |

Suggested actions: protect Champions (early access, no discounts needed); win back At-risk customers before they drift to Lost; nudge Promising customers into a second and third order.

![Segments](figures/segments.png)
![Segment profiles](figures/profiles.png)

### Honest note on cluster quality

Silhouette = **0.34**, Davies-Bouldin = 1.01, bootstrap stability (ARI) = 0.86. Real RFM data is a continuum, not a set of separated blobs, so a silhouette near 0.3 to 0.4 is normal. An earlier version of this project reported 0.45, but it got that by deleting 15% of customers (the biggest ones) as "outliers". The current version keeps everyone, which is why the number is lower but the result is more useful. Details in [reports/methodology.md](reports/methodology.md).

## What changed from v1, and why

| v1 | Now | Why |
|---|---|---|
| Removed customers beyond 1.5 × IQR on R, F or M (4,371 → 3,681) | `log1p` transform, keep everyone | The deleted customers are the most valuable ones; a segmentation that ignores them is misleading |
| k = 3 picked from elbow | k = 4, chosen using silhouette **and** bootstrap stability **and** usefulness | Silhouette alone says k = 2 (active/inactive), too coarse to act on |
| Clusters called 0, 1, 2 | Named from their RFM profile, with revenue share | Gives the reader the conclusion directly |
| New-customer example refit the model | One saved scikit-learn `Pipeline` (log → scale → K-means) | No train/serve mismatch |
| Everything in a 7 MB notebook | `src/` package + `scripts/run_pipeline.py` + thin notebook | Reproducible, readable, testable |
| Cancelled-invoice handling unclear | Cancellations removed explicitly and counted | See cleaning log below |

## Data

[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, 2015): 541,909 transaction lines, UK gift retailer, 1 Dec 2010 to 9 Dec 2011. Source and licence note in [data/README.md](data/README.md).

Cleaning (counts printed by the pipeline): 135,080 lines without a customer ID, 5,225 duplicates, 8,872 cancellations and 40 non-positive quantity or price lines removed → 392,692 lines, 4,338 customers.

## Repository layout

```
├── data/raw/online_retail.xlsx      input data
├── src/customer_segmentation/       data.py, rfm.py, model.py, plots.py
├── scripts/run_pipeline.py          one command regenerates everything
├── notebooks/customer_segmentation.ipynb   walkthrough
├── reports/                         methodology.md, k_scan.csv, segment_profile.csv, metrics.json
├── figures/                         generated plots
└── requirements.txt
```

## Run it

```powershell
pip install -r requirements.txt
python scripts/run_pipeline.py        # add --k 3 or --k 5 to try other values
```

## Limitations and next steps

- **No ground truth.** Segments are validated by internal metrics and stability, not by business outcomes. A real test would be a campaign A/B test.
- **One year of data**, one shop, mostly wholesale-style gift buyers. Results may not transfer.
- **Returns are excluded**, not netted off, so Monetary is gross spend.
- **K-means assumes roughly spherical clusters.** A Gaussian mixture is a natural comparison.
- Next: add average basket value and customer tenure as features; add unit tests for `clean_transactions` and `name_segments`.
