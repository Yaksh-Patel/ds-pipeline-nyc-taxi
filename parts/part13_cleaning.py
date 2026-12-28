"""Part 13d: does our own fare rule explain the January 2025 difference?

In 2025 many Flex Fare trips carry a negative fare_amount and a positive total. The shared
cleaning rule (fare_amount > 0) drops them. Here they are put back and everything is re-read.

python parts/part13_cleaning.py
"""

import duckdb
import joblib
import pandas as pd
from part13_more import congestion

from taxi.data import RAW, ROOT, SEED, save_result

BASE = """trip_distance > 0 AND trip_distance < 100 AND total_amount > 0
  AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) BETWEEN 60 AND 10800"""
con = duckdb.connect()
con.execute("SET threads=2")


def sample(month, where, n):
    d = con.sql(f"""
        SELECT PULocationID, DOLocationID, p.Borough AS pu_borough, d.Borough AS do_borough, VendorID,
          passenger_count::DOUBLE AS passenger_count, hour(tpep_pickup_datetime) AS hour,
          isodow(tpep_pickup_datetime) - 1 AS dow, month(tpep_pickup_datetime) AS month,
          trip_distance, date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duration_min
        FROM read_parquet('{RAW}/yellow_tripdata_{month}.parquet') t
        LEFT JOIN read_csv('{RAW}/taxi_zone_lookup.csv') p ON p.LocationID = t.PULocationID
        LEFT JOIN read_csv('{RAW}/taxi_zone_lookup.csv') d ON d.LocationID = t.DOLocationID
        WHERE strftime(tpep_pickup_datetime, '%Y-%m') = '{month}' AND {where}
        ORDER BY hash(tpep_pickup_datetime, PULocationID, DOLocationID, {SEED}) LIMIT {n}""").df()
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["is_night"] = ((d["hour"] >= 22) | (d["hour"] < 6)).astype(int)
    return d


def main():
    model = joblib.load(ROOT / "artifacts/duration_model.joblib").set_params(model__n_jobs=2)
    hist = model.named_steps["history"]
    res = {}
    for m in ("2024-01", "2024-06", "2025-01"):
        n, dropped = (
            con.sql(f"""SELECT count(*) FILTER ({BASE}), count(*) FILTER ({BASE} AND fare_amount <= 0)
            FROM read_parquet('{RAW}/yellow_tripdata_{m}.parquet')""").fetchall()[0]
        )
        r = {"valid_otherwise": n, "removed_by_fare_rule": dropped, "share_removed": dropped / n}
        for name, w in (("kept", "fare_amount > 0"), ("removed", "fare_amount <= 0"), ("all", "TRUE")):
            d = sample(m, f"{BASE} AND {w}", 100_000)
            e = d.duration_min - model.predict(d)
            b = (d.duration_min - hist.transform(d)["pair_median_min"]).abs().mean()
            r[name] = {
                "n": len(d),
                "mean_minutes": d.duration_min.mean(),
                "mae": e.abs().mean(),
                "bias": e.mean(),
                "skill": 1 - e.abs().mean() / b,
                "missing_passenger": d.passenger_count.isna().mean(),
            }
        res[m] = r
    c = congestion(BASE)
    c.pop("_zones")
    save_result(13, {"cleaning": res, "congestion_fare_rule_relaxed": c})
    print(
        pd.DataFrame(
            {(m, k): v for m, r in res.items() for k, v in r.items() if isinstance(v, dict)}
        ).T.round(3)
    )
    print({m: {k: v for k, v in r.items() if not isinstance(v, dict)} for m, r in res.items()})
    print(pd.DataFrame({k: v for k, v in c.items() if isinstance(v, dict)}).T.round(2))


if __name__ == "__main__":
    main()
