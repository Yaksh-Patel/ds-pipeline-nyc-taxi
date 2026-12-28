"""Part 3b: raw -> clean, with every rejected row accounted for; joins that go wrong; point in time.

python parts/part03_pipeline.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import duckdb
import pandas as pd
from pandas.testing import assert_frame_equal

from taxi.data import LATER, MONTHS, RAW, TRAIN, build, load, save_result

con = duckdb.connect()
con.sql("SET threads = 2")

# First rule that fails names the reason. Order matters for the counts, not for what survives.
LABELLED = """
WITH t AS (
  SELECT *, date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duration_min
  FROM read_parquet('{raw}/yellow_tripdata_{month}.parquet'))
SELECT *, CASE
    WHEN strftime(tpep_pickup_datetime, '%Y-%m') <> '{month}' THEN '1 pickup outside the month'
    WHEN duration_min < 1                                     THEN '2 under a minute'
    WHEN duration_min > 180                                   THEN '3 over three hours'
    WHEN trip_distance <= 0                                   THEN '4 zero distance'
    WHEN trip_distance >= 100                                 THEN '5 100 miles or more'
    WHEN fare_amount <= 0 OR total_amount <= 0                THEN '6 fare or total not positive'
  END AS reject_reason
FROM t"""


def label(month: str) -> None:
    con.sql(f"CREATE OR REPLACE TEMP TABLE bronze AS {LABELLED.format(raw=RAW, month=month)}")


def cleaning_counts() -> dict:
    out = {}
    for m in MONTHS:
        label(m)
        rows = con.execute(
            "SELECT coalesce(reject_reason, 'kept'), count(*) FROM bronze GROUP BY 1"
        ).fetchall()
        r = dict(sorted(rows))
        r["raw"] = con.execute("SELECT count(*) FROM bronze").fetchall()[0][0]
        assert r["raw"] == sum(v for k, v in r.items() if k != "raw")
        r["removed_share"] = 1 - r["kept"] / r["raw"]
        r["over_23_hours"] = con.execute(
            "SELECT count(*) FROM bronze WHERE duration_min BETWEEN 1380 AND 1440"
        ).fetchall()[0][0]
        r["max_miles"] = con.execute("SELECT max(trip_distance) FROM bronze").fetchall()[0][0]
        lo, hi = con.execute(
            "SELECT min(tpep_pickup_datetime), max(tpep_pickup_datetime) FROM bronze"
        ).fetchall()[0]
        r["pickup_range"] = [str(lo), str(hi)]
        out[m] = r
    return out


def refunds() -> dict:
    label("2024-01")
    n, matched = con.execute("""
      WITH n AS (SELECT * FROM bronze WHERE total_amount < 0)
      SELECT count(*), count(*) FILTER (EXISTS (
        SELECT 1 FROM bronze p
        WHERE p.VendorID = n.VendorID AND p.tpep_pickup_datetime = n.tpep_pickup_datetime
          AND p.tpep_dropoff_datetime = n.tpep_dropoff_datetime AND p.PULocationID = n.PULocationID
          AND p.DOLocationID = n.DOLocationID AND p.total_amount = -n.total_amount))
      FROM n""").fetchall()[0]
    key = "VendorID, tpep_pickup_datetime, tpep_dropoff_datetime, PULocationID, DOLocationID"
    dup = "SELECT count(*) - count(DISTINCT ({key})) FROM bronze {w}"
    return {
        "negative_total_jan": n,
        "with_matching_original": matched,
        "repeat_trip_keys_raw": con.execute(dup.format(key=key, w="")).fetchall()[0][0],
        "repeat_trip_keys_clean": con.execute(
            dup.format(key=key, w="WHERE reject_reason IS NULL")
        ).fetchall()[0][0],
    }


def negative_fare_positive_total() -> dict:
    """Flex Fare trips (payment_type 0) can carry a negative meter fare and a positive total: not refunds."""
    out = {}
    for m in MONTHS:
        label(m)
        n, flex, by_rule_6, mins, miles, total, fare = con.execute("""
          SELECT count(*) FILTER (odd), count(*) FILTER (payment_type = 0),
                 count(*) FILTER (odd AND reject_reason LIKE '6%'),
                 median(duration_min) FILTER (odd), median(trip_distance) FILTER (odd), median(total_amount) FILTER (odd),
                 median(fare_amount) FILTER (odd)
          FROM (SELECT *, payment_type = 0 AND fare_amount < 0 AND total_amount > 0 AS odd FROM bronze)""").fetchall()[0]
        # A refund has a twin: the same trip with a positive fare. Almost none of these do.
        twins = con.execute("""
          SELECT count(*) FROM bronze n
          WHERE payment_type = 0 AND fare_amount < 0 AND total_amount > 0 AND EXISTS (
            SELECT 1 FROM bronze p
            WHERE p.VendorID = n.VendorID AND p.tpep_pickup_datetime = n.tpep_pickup_datetime
              AND p.tpep_dropoff_datetime = n.tpep_dropoff_datetime AND p.PULocationID = n.PULocationID
              AND p.DOLocationID = n.DOLocationID AND p.fare_amount > 0)""").fetchall()[0][0]
        out[m] = {
            "rows": n,
            "share_of_flex_fare": n / flex,
            "rejected_by_the_fare_rule": by_rule_6,
            "with_a_positive_fare_twin": twins,
            "median_fare": fare,
            "median_min": mins,
            "median_miles": miles,
            "median_total": total,
        }
    return out


def clock_change() -> dict:
    """Local time with no time zone: 2 am became 3 am on 10 March 2024, so trips across it gain an hour."""
    label("2024-03")
    q = """SELECT count(*), median(duration_min) FROM bronze WHERE reject_reason IS NULL
           AND tpep_pickup_datetime  >= TIMESTAMP '{d} 01:00' AND tpep_pickup_datetime < TIMESTAMP '{d} 02:00'
           AND tpep_dropoff_datetime >= TIMESTAMP '{d} {h}:00' AND tpep_dropoff_datetime < TIMESTAMP '{d} 05:00'"""
    n, med = con.execute(q.format(d="2024-03-10", h="03")).fetchall()[0]
    n0, med0 = con.execute(q.format(d="2024-03-03", h="02")).fetchall()[0]
    gap = "SELECT count(*) FROM bronze WHERE tpep_pickup_datetime >= TIMESTAMP '{d} 02:00' AND tpep_pickup_datetime < TIMESTAMP '{d} 03:00'"
    return {
        "trips": n,
        "median_min": med,
        "week_before_trips": n0,
        "week_before_median_min": med0,
        "pickups_2_to_3am_that_night": con.execute(gap.format(d="2024-03-10")).fetchall()[0][0],
        "pickups_2_to_3am_week_before": con.execute(gap.format(d="2024-03-03")).fetchall()[0][0],
    }


def lost_by_vendor() -> dict:
    label("2025-01")
    q = """SELECT VendorID, count(*) AS raw, count(*) FILTER (reject_reason IS NULL) AS kept,
           avg((tpep_pickup_datetime = tpep_dropoff_datetime)::INT) AS same_start_and_end
           FROM bronze GROUP BY 1 ORDER BY 1"""
    return con.sql(q).df().set_index("VendorID").to_dict("index")


def joins() -> dict:
    label("2024-01")
    con.sql(f"CREATE OR REPLACE TEMP TABLE zones AS FROM read_csv('{RAW}/taxi_zone_lookup.csv')")
    con.sql(
        "CREATE OR REPLACE TEMP TABLE silver AS SELECT * EXCLUDE reject_reason FROM bronze WHERE reject_reason IS NULL"
    )
    con.sql("""CREATE OR REPLACE TEMP TABLE rate_codes AS SELECT * FROM (VALUES
      (1, 'Standard'), (2, 'JFK'), (3, 'Newark'), (4, 'Nassau or Westchester'),
      (5, 'Negotiated'), (6, 'Group ride'), (99, 'Unknown')) v(RatecodeID, rate_name)""")
    n = lambda q: con.execute(q).fetchall()[0][0]
    named = "WITH s AS (SELECT s.*, z.Zone AS pu_zone FROM silver s JOIN zones z ON z.LocationID = s.PULocationID)"
    pdz = pd.read_csv(RAW / "taxi_zone_lookup.csv")
    na_ids = pdz.loc[pdz["Borough"].isna(), "LocationID"].tolist()
    return {
        "silver": n("SELECT count(*) FROM silver"),
        "join_on_id": n("SELECT count(*) FROM silver s LEFT JOIN zones z ON z.LocationID = s.PULocationID"),
        "join_on_zone_name": n(f"{named} SELECT count(*) FROM s LEFT JOIN zones z ON z.Zone = s.pu_zone"),
        "corona_trips": n("SELECT count(*) FROM silver WHERE PULocationID IN (56, 57)"),
        "duplicated_zone_names": pdz[pdz.duplicated("Zone", keep=False) & pdz["Zone"].notna()]["Zone"]
        .value_counts()
        .to_dict(),
        "inner_join_rate_code": n("SELECT count(*) FROM silver JOIN rate_codes USING (RatecodeID)"),
        "null_rate_code": n("SELECT count(*) FROM silver WHERE RatecodeID IS NULL"),
        "borough_nan_in_pandas_ids": na_ids,
        "trips_touching_those_ids": n(
            f"SELECT count(*) FROM silver WHERE PULocationID IN {tuple(na_ids + [-1])} OR DOLocationID IN {tuple(na_ids + [-1])}"
        ),
    }


def point_in_time() -> dict:
    """Feature: the route's average minutes 'on the day'. Scored alone against March trips."""
    parts = [
        f"SELECT tpep_pickup_datetime AS pickup_at, tpep_dropoff_datetime AS dropoff_at, PULocationID, DOLocationID,"
        f" duration_min FROM ({LABELLED.format(raw=RAW, month=m)}) WHERE reject_reason IS NULL"
        for m in TRAIN
    ]
    con.sql(f"CREATE OR REPLACE TEMP TABLE trips AS {' UNION ALL '.join(parts)}")
    # A trip counts on the day it ENDED: that is when its duration became known.
    con.sql("""CREATE OR REPLACE TEMP TABLE route_day AS
      SELECT CAST(dropoff_at AS DATE) AS day, PULocationID, DOLocationID,
             avg(duration_min) AS avg_min, count(*) AS n
      FROM trips GROUP BY ALL""")
    con.sql("""CREATE OR REPLACE TEMP TABLE scored AS
      SELECT t.duration_min, same.avg_min AS leaky, same.n AS n_same_day, past.avg_min AS honest
      FROM (SELECT *, CAST(pickup_at AS DATE) AS pickup_day FROM trips
            WHERE pickup_at >= TIMESTAMP '2024-03-01') t
      LEFT JOIN route_day same
        ON same.PULocationID = t.PULocationID AND same.DOLocationID = t.DOLocationID AND same.day = t.pickup_day
      ASOF LEFT JOIN route_day past
        ON past.PULocationID = t.PULocationID AND past.DOLocationID = t.DOLocationID AND t.pickup_day > past.day""")
    q = """SELECT count(*), avg(abs(duration_min - leaky)), avg(abs(duration_min - honest)),
                  count(*) FILTER (n_same_day <= 5),
                  avg(abs(duration_min - leaky)) FILTER (n_same_day <= 5),
                  avg(abs(duration_min - honest)) FILTER (n_same_day <= 5),
                  avg((n_same_day = 1)::INT)
           FROM scored WHERE leaky IS NOT NULL AND honest IS NOT NULL"""
    k = [
        "march_trips",
        "mae_same_day_leaky",
        "mae_as_of_honest",
        "sparse_trips",
        "sparse_mae_leaky",
        "sparse_mae_honest",
        "share_only_trip_that_day",
    ]
    out = dict(zip(k, con.execute(q).fetchall()[0], strict=True))
    out["march_total"] = con.execute("SELECT count(*) FROM scored").fetchall()[0][0]
    return out


def publish(month: str, dest: Path) -> int:
    """Idempotent: the partition is replaced whole, so a rerun cannot double it."""
    final = dest / f"month_id={month}" / "part.parquet"
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(".tmp")
    con.sql(f"""COPY (SELECT * EXCLUDE reject_reason FROM ({LABELLED.format(raw=RAW, month=month)})
                WHERE reject_reason IS NULL) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)""")
    os.replace(tmp, final)  # atomic on one filesystem: readers see the old file or the new one
    return con.execute(f"SELECT count(*) FROM read_parquet('{dest}/*/part.parquet')").fetchall()[0][0]


def reruns() -> dict:
    with tempfile.TemporaryDirectory() as d:
        first, second = publish("2024-01", Path(d)), publish("2024-01", Path(d))
    con.sql("CREATE OR REPLACE TEMP TABLE appended AS SELECT * FROM silver")
    con.sql("INSERT INTO appended SELECT * FROM silver")
    appended = con.execute("SELECT count(*) FROM appended").fetchall()[0][0]
    assert_frame_equal(build("2024-05"), build("2024-05"))
    return {
        "replace_run_1": first,
        "replace_run_2": second,
        "append_after_2_runs": appended,
        "gold_rebuild_identical": True,
    }


def drift() -> dict:
    cols = {
        m: con.sql(f"DESCRIBE FROM read_parquet('{RAW}/yellow_tripdata_{m}.parquet')").df() for m in MONTHS
    }
    base = set(zip(cols[TRAIN[0]]["column_name"], cols[TRAIN[0]]["column_type"], strict=True))
    out = {}
    for m in MONTHS:
        now = set(zip(cols[m]["column_name"], cols[m]["column_type"], strict=True))
        nulls, unknown = (
            con.execute(f"""SELECT avg((passenger_count IS NULL)::INT), sum(((passenger_count IS NULL) <> (payment_type = 0))::INT)
            FROM read_parquet('{RAW}/yellow_tripdata_{m}.parquet')""").fetchall()[0]
        )
        vendors = con.execute(
            f"SELECT DISTINCT VendorID FROM read_parquet('{RAW}/yellow_tripdata_{m}.parquet') ORDER BY 1"
        ).fetchall()
        out[m] = {
            "new_columns": sorted(c for c, _ in now - base),
            "lost_columns": sorted(c for c, _ in base - now),
            "null_passenger_count": nulls,
            "null_but_not_payment_0": unknown,
            "vendors": [v for (v,) in vendors],
        }
    return out


if __name__ == "__main__":
    r = {
        "cleaning": cleaning_counts(),
        "refunds": refunds(),
        "negative_fare_positive_total": negative_fare_positive_total(),
        "clock_change": clock_change(),
        "lost_by_vendor_2025_01": lost_by_vendor(),
        "joins": joins(),
        "reruns": reruns(),
        "point_in_time": point_in_time(),
        "drift": drift(),
        "gold_shape_train": list(load(TRAIN).shape),
        "later": LATER,
    }
    save_result(3, r)
    print(pd.DataFrame(r["cleaning"]).to_string())
    for k in list(r)[1:]:
        print(k, r[k])
