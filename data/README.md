# Data

`raw/online_retail.xlsx` is the **Online Retail** dataset, unmodified.

- Source: https://archive.ics.uci.edu/dataset/352/online+retail
- Citation: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
- Content: 541,909 invoice lines, 1 Dec 2010 to 9 Dec 2011, UK-based non-store online retailer.
- Licence: the UCI page lists this dataset under **CC BY 4.0**, which permits redistribution with attribution. Re-check the licence on the UCI page before submitting, since terms can change.

| Column | Meaning |
|---|---|
| InvoiceNo | Invoice id; starts with `C` for a cancellation |
| StockCode, Description | Product |
| Quantity, UnitPrice | Units and price in GBP |
| InvoiceDate | Timestamp |
| CustomerID | Customer id (missing for ~25% of lines) |
| Country | Customer country |
