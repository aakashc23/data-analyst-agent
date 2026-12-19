"""
scripts/make_sample_data.py

Builds sample_data/retail_sales.csv, the demo dataset behind the
"Try sample dataset" button. Deterministic (fixed seed), so re-running it
gives the same file. A few data-quality issues are planted on purpose
(missing values, duplicate rows, one bad price) so the profiler has
something to report.

Run:  python scripts/make_sample_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "sample_data" / "retail_sales.csv"

CATALOG = {
    "Electronics": {"Headphones": 79, "Keyboard": 49, "Monitor": 219, "Webcam": 59},
    "Home": {"Desk Lamp": 29, "Office Chair": 189, "Bookshelf": 99},
    "Clothing": {"Hoodie": 45, "Sneakers": 89, "Jacket": 129},
    "Books": {"Data Science Handbook": 39, "Python Crash Course": 35, "Statistics 101": 29},
}
REGIONS = {"North": 1.15, "South": 0.9, "East": 1.0, "West": 1.05}
SEGMENTS = ["Consumer", "Small Business", "Corporate"]


def build(n: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    categories = rng.choice(list(CATALOG), n, p=[0.35, 0.25, 0.25, 0.15])
    products = [rng.choice(list(CATALOG[c])) for c in categories]
    prices = np.array([CATALOG[c][p] for c, p in zip(categories, products)], dtype=float)
    regions = rng.choice(list(REGIONS), n)

    # Seasonality: Q4 sells more; North buys more
    month = dates.month.to_numpy()
    seasonal = np.where(month >= 10, 1.6, np.where(month <= 2, 0.8, 1.0))
    region_boost = np.array([REGIONS[r] for r in regions])
    units = np.maximum(1, rng.poisson(3 * seasonal * region_boost)).astype(int)

    discount = rng.choice([0.0, 0.05, 0.1, 0.2], n, p=[0.55, 0.2, 0.15, 0.1])
    revenue = np.round(units * prices * (1 - discount), 2)
    rating = np.clip(np.round(rng.normal(4.1, 0.7, n), 1), 1, 5)
    returned = rng.random(n) < np.where(discount >= 0.2, 0.12, 0.05)

    df = pd.DataFrame({
        "order_id": [f"ORD-{10000 + i}" for i in range(n)],
        "order_date": dates.strftime("%Y-%m-%d"),
        "region": regions,
        "category": categories,
        "product": products,
        "customer_segment": rng.choice(SEGMENTS, n, p=[0.6, 0.25, 0.15]),
        "units": units,
        "unit_price": prices,
        "discount": discount,
        "revenue": revenue,
        "rating": rating,
        "returned": returned,
    })

    # Planted data-quality issues
    df.loc[rng.choice(n, 30, replace=False), "rating"] = np.nan
    df.loc[rng.choice(n, 12, replace=False), "customer_segment"] = np.nan
    df.loc[17, "unit_price"] = 2190.0          # a typo: 219 → 2190
    df.loc[17, "revenue"] = round(df.loc[17, "units"] * 2190.0 * (1 - df.loc[17, "discount"]), 2)
    df = pd.concat([df, df.iloc[[5, 99, 250]]], ignore_index=True)  # duplicate rows
    return df.sort_values("order_date", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    build().to_csv(OUT, index=False)
    print(f"Wrote {OUT}")
