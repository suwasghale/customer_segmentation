# Methodology

## 1. Cleaning
Rows are dropped in this order (counts from `reports/metrics.json`): no `CustomerID` (135,080), exact duplicates (5,225), cancellation invoices starting with `C` (8,872), non-positive quantity or price (40). Result: 392,692 lines, 4,338 customers. Customers are required because a segment needs someone to assign.

## 2. RFM features
- **Recency:** days from the customer's last order to the day after the last invoice in the data.
- **Frequency:** number of distinct invoices.
- **Monetary:** sum of Quantity × UnitPrice (GBP), purchases only.

## 3. Preprocessing
All three features are right-skewed (Monetary skew is about 19). K-means uses Euclidean distance, so a few huge buyers would dominate. v1 deleted them with a 1.5 × IQR rule. v2 applies `log1p` instead, then standardises. Nobody is removed. Figure: `figures/rfm_distributions.png`.

## 4. Choosing k
`reports/k_scan.csv` holds, for k = 2..8: inertia, silhouette, Davies-Bouldin and bootstrap stability (mean Adjusted Rand Index between the full-data clustering and models refit on 20 bootstrap resamples).

- k = 2 has the best silhouette (0.43) and stability (0.98) but only separates active from inactive customers.
- k = 3 to 8 all have silhouette 0.30 to 0.34: there is no sharp natural k, as expected for RFM data.
- k = 4 was chosen as the smallest k that separates top customers, mid-value customers who are slipping, new/low-value customers, and lapsed customers, with stability 0.86. This is a judgement call, and `--k` lets you change it.

Silhouette scores are not comparable with v1 (0.45): v1 clustered a filtered subset of 3,681 customers.

## 5. Segment naming
Clusters are named from their mean RFM by `name_segments`, not by label number (K-means labels are arbitrary). Highest mean Monetary = Champions; highest mean Recency among the rest = Lost; the remaining two are ordered by recency (Promising, At risk).

## 6. Limitations
No ground truth; one year; returns excluded; spherical-cluster assumption; names are heuristic. See README.
