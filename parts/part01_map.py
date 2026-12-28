"""Part 1, the map: the handful of facts the opening post quotes about the running example.

    python parts/part01_map.py        # writes results/part01.json

Nothing is modelled here. It counts the raw files, applies the shared cleaning
rules, and reads the shared model's scores back from results/part00.json.
"""

from __future__ import annotations

import json

import duckdb

from taxi.data import MONTHS, RAW, RESULTS, TEST, TRAIN, VALID, load, save_result, splits
from taxi.features import LATE_BY, ZonePairHistory, is_late

con = duckdb.connect()


def raw_facts(month: str) -> dict:
    f = f"{RAW}/yellow_tripdata_{month}.parquet"
    cols = [r[0] for r in con.sql(f"DESCRIBE SELECT * FROM read_parquet('{f}')").fetchall()]
    rows, no_pax, kept = con.sql(f"""
        WITH t AS (
          SELECT *, date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duration_min
          FROM read_parquet('{f}'))
        SELECT count(*),
               avg((passenger_count IS NULL)::INT),
               avg((strftime(tpep_pickup_datetime, '%Y-%m') = '{month}'   -- same rules as taxi.data
                    AND duration_min BETWEEN 1 AND 180
                    AND trip_distance > 0 AND trip_distance < 100
                    AND fare_amount > 0 AND total_amount > 0)::INT)
        FROM t""").fetchall()[0]
    return {
        "rows": rows,
        "columns": len(cols),
        "has_cbd_congestion_fee": "cbd_congestion_fee" in cols,
        "passenger_count_missing": no_pax,
        "share_kept_by_cleaning": kept,
    }


raw = {m: raw_facts(m) for m in MONTHS}

tr, va, te = splits()
history = ZonePairHistory().fit(tr)  # "this route's usual time", from training months only
late = {
    name: float(is_late(history.transform(d)).mean())
    for name, d in (("train", tr), ("valid", va), ("test", te))
}

y = tr["duration_min"]
example = {
    "split": {"train": TRAIN, "valid": VALID, "test": TEST},
    "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
    "train_duration_min": {
        "median": y.median(),
        "mean": y.mean(),
        "p10": y.quantile(0.10),
        "p90": y.quantile(0.90),
    },
    "pickup_zones_in_train": tr["PULocationID"].nunique(),
    "zone_pairs_in_train": len(tr.groupby(["PULocationID", "DOLocationID"])),
    "zone_pairs_with_5_plus_trips": len(history.pair_),
    "share_pickups_manhattan_train": float((tr["pu_borough"] == "Manhattan").mean()),
    "late_by_minutes": LATE_BY,
    "late_rate": late,
    "median_duration_by_month": {m: float(load([m])["duration_min"].median()) for m in MONTHS},
}

part00 = json.loads((RESULTS / "part00.json").read_text())  # the shared model's scores

save_result(1, {"raw": raw, "example": example, "test_mae_from_part00": part00["test"]})
print(
    json.dumps(
        {"raw": raw, "example": example, "test_mae_from_part00": part00["test"]}, indent=2, default=float
    )
)
