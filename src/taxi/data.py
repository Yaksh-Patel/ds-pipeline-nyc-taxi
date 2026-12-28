"""Raw TLC files -> one clean, sampled table per month. Every part starts here.

Both supervised targets are predicted AT PICKUP, the moment the passenger gets in.
That moment decides which columns are legal features:

  duration_min  regression: how long will this trip take?
  is_late       classification: will it take more than 10 minutes longer than this route
                usually does? (built in features.py, because "usually" has to be
                learned from training data only)

The metered trip_distance, the fare, tolls and tip do not exist yet at pickup.
Using any of them is leakage, however good the score looks.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, PROCESSED, RESULTS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "results"
SEED = 42

TRAIN, VALID, TEST = ["2024-01", "2024-02", "2024-03"], ["2024-04"], ["2024-05"]
LATER = ["2024-06", "2025-01"]  # untouched until the monitoring part
MONTHS = TRAIN + VALID + TEST + LATER
SAMPLE = 100_000  # rows kept per month, after cleaning

# Known when the passenger gets in. Everything else is learned later.
AT_PICKUP = [
    "PULocationID",
    "DOLocationID",
    "pu_borough",
    "do_borough",
    "VendorID",
    "passenger_count",
    "hour",
    "dow",
    "month",
    "is_weekend",
    "is_night",
]
NOT_YET_KNOWN = [
    "trip_distance",
    "fare_amount",
    "extra",
    "tolls_amount",
    "congestion_surcharge",
    "airport_fee",
    "tip_amount",
    "total_amount",
    "payment_type",
    "RatecodeID",
]


def _sql(month: str) -> str:
    return f"""
    WITH t AS (
      SELECT *, date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duration_min,
             row_number() OVER () AS rn
      FROM read_parquet('{RAW}/yellow_tripdata_{month}.parquet'))
    SELECT tpep_pickup_datetime AS pickup_at, duration_min, trip_distance, passenger_count,
           VendorID, RatecodeID, PULocationID, DOLocationID, payment_type, fare_amount, extra,
           tolls_amount, congestion_surcharge, Airport_fee AS airport_fee, tip_amount, total_amount,
           p.Borough AS pu_borough, p.Zone AS pu_zone, d.Borough AS do_borough,
           hour(tpep_pickup_datetime) AS hour, isodow(tpep_pickup_datetime) - 1 AS dow,
           '{month}' AS month_id, month(tpep_pickup_datetime) AS month
    FROM t LEFT JOIN read_csv('{RAW}/taxi_zone_lookup.csv') p ON p.LocationID = t.PULocationID
           LEFT JOIN read_csv('{RAW}/taxi_zone_lookup.csv') d ON d.LocationID = t.DOLocationID
    WHERE strftime(tpep_pickup_datetime, '%Y-%m') = '{month}'   -- stray dates exist in the files
      AND duration_min BETWEEN 1 AND 180
      AND trip_distance > 0 AND trip_distance < 100
      AND fare_amount > 0 AND total_amount > 0                  -- mostly refunds and voids; see Part 3 for the exceptions
    ORDER BY hash(rn, {SEED}) LIMIT {SAMPLE}"""


def build(month: str) -> pd.DataFrame:
    df = duckdb.connect().sql(_sql(month)).df()
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] < 6)).astype(int)
    return df


def load(months: list[str]) -> pd.DataFrame:
    """Cleaned, sampled months, built once and cached as Parquet."""
    out = []
    for m in months:
        f = PROCESSED / f"trips_{m}.parquet"
        if not f.exists():
            PROCESSED.mkdir(parents=True, exist_ok=True)
            build(m).to_parquet(f, index=False)
        d = pd.read_parquet(f)
        # DuckDB hands back nullable Int64; scikit-learn wants plain floats with NaN
        ints = d.select_dtypes("Int64").columns
        out.append(
            d.astype(
                {c: "float64" for c in ints if d[c].isna().any()}
                | {c: "int64" for c in ints if not d[c].isna().any()}
            )
        )
    d = pd.concat(out, ignore_index=True)
    return d.astype({"passenger_count": "float64", "RatecodeID": "float64"})


def splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train / validation / test by month: never a random split across time."""
    return load(TRAIN), load(VALID), load(TEST)


def save_result(part: int, results: dict) -> None:
    """Every number quoted in a post is read from results/partNN.json."""
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / f"part{part:02d}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps(old | results, indent=2, default=float) + "\n")


if __name__ == "__main__":
    for m in MONTHS:
        d = load([m])
        print(
            m,
            len(d),
            "missing passenger_count",
            round(d.passenger_count.isna().mean(), 4),
            "median min",
            round(d.duration_min.median(), 2),
        )
