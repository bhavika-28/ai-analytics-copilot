"""Generate a synthetic retail dataset so the app runs out of the box (no download needed).

For your CV project, swap in a real dataset (e.g. Kaggle 'Superstore') and say so in the README.
Run: python make_sample_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 4000

catalog = {
    "Technology": {"Phones": 600, "Accessories": 60, "Machines": 900},
    "Furniture": {"Chairs": 350, "Tables": 500, "Bookcases": 300},
    "Office Supplies": {"Paper": 25, "Binders": 30, "Storage": 90},
}
regions = ["West", "East", "Central", "South"]
segments = ["Consumer", "Corporate", "Home Office"]

rows = []
dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, N), unit="D")
for i in range(N):
    cat = rng.choice(list(catalog))
    sub = rng.choice(list(catalog[cat]))
    qty = int(rng.integers(1, 8))
    discount = float(rng.choice([0, 0, 0, 0.1, 0.2, 0.3, 0.4, 0.5]))
    sales = round(catalog[cat][sub] * qty * (1 - discount) * rng.uniform(0.85, 1.15), 2)
    margin = 0.28 - 0.75 * discount + rng.normal(0, 0.04)  # heavy discounts destroy profit
    rows.append({
        "Order ID": f"ORD-{10000 + i}",
        "Order Date": dates[i].strftime("%Y-%m-%d"),
        "Customer ID": f"C-{rng.integers(1, 700):04d}",
        "Segment": rng.choice(segments),
        "Region": rng.choice(regions, p=[0.32, 0.28, 0.24, 0.16]),
        "Category": cat,
        "Sub-Category": sub,
        "Sales": sales,
        "Quantity": qty,
        "Discount": discount,
        "Profit": round(sales * margin, 2),
    })

pd.DataFrame(rows).to_csv("sample_data/sample_sales.csv", index=False)
print("Wrote sample_data/sample_sales.csv with", N, "rows")
