"""Made-up trips: small, seeded, built in memory. No taxi files needed."""

import numpy as np
import pandas as pd


def make_trips(n: int = 4_000, seed: int = 0) -> pd.DataFrame:
    """Trips between ten made-up zones on a line; the evening rush is slower."""
    r = np.random.default_rng(seed)
    pu, do = r.integers(1, 11, n), r.integers(1, 11, n)
    at = pd.Timestamp("2024-01-01") + pd.to_timedelta(r.integers(0, 28 * 24 * 60, n), unit="min")
    miles = (np.abs(pu - do) + 0.5) * r.normal(1, 0.05, n)
    mph = np.where((at.hour >= 16) & (at.hour < 19), 8.0, 14.0)
    d = pd.DataFrame(
        {
            "pickup_at": at,
            "duration_min": np.clip(miles / mph * 60 * r.lognormal(0, 0.15, n), 1, 180),
            "trip_distance": miles,
            "passenger_count": np.where(r.random(n) < 0.05, np.nan, r.integers(1, 5, n)),
            "VendorID": r.integers(1, 3, n),
            "RatecodeID": 1.0,
            "PULocationID": pu,
            "DOLocationID": do,
            "payment_type": 1,
            "pu_borough": np.where(pu <= 7, "Manhattan", "Queens"),
            "do_borough": np.where(do <= 7, "Manhattan", "Queens"),
            "hour": at.hour,
            "dow": at.day_of_week,
            "month": at.month,
        }
    )
    d["fare_amount"] = 3 + 3 * d["trip_distance"]
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["is_night"] = ((d["hour"] >= 22) | (d["hour"] < 6)).astype(int)
    return d
