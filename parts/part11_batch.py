"""Part 11: batch scoring that is safe to run twice, and the numbers used to size it.

    python parts/part11_batch.py      # backfill May 2024, measure, write results/part11.json

One partition per model version and pickup day. A day is built in a staging
folder outside the table, read back, and then swapped into place with two
renames, so a crash never leaves half a day behind and a re-run replaces the
day instead of adding to it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from taxi.data import AT_PICKUP, RAW, ROOT, TEST, TRAIN, load, save_result

MODEL = ROOT / "artifacts/duration_model.joblib"
OUT = ROOT / "artifacts/part11/predictions"


def model_version(path: Path = MODEL) -> str:
    """The file's own fingerprint: same bytes, same version, on any machine."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def score_day(model, version: str, day: str, trips: pd.DataFrame, out: Path = OUT) -> Path:
    """Score one pickup day and publish it as one partition."""
    final = out / f"model_version={version}" / f"pickup_date={day}"
    # Build the day OUTSIDE the table, under a name no other run can have:
    # no reader's glob can see it, and two runs cannot trample each other.
    stage = out.with_name(out.name + "_staging") / uuid.uuid4().hex
    old = stage.with_name(stage.name + "_old")
    stage.mkdir(parents=True)
    try:
        pred = trips[["trip_id"]].copy()
        pred["predicted_min"] = model.predict(trips[AT_PICKUP]).round(3)
        if pred["predicted_min"].isna().any():
            raise ValueError(f"{day}: missing predictions")
        if pred["trip_id"].duplicated().any():
            raise ValueError(f"{day}: repeated trip ids")
        pred.to_parquet(stage / "part-0.parquet", index=False)
        # read back what was written
        on_disk = pq.read_metadata(stage / "part-0.parquet").num_rows
        if on_disk != len(trips):
            raise ValueError(f"{day}: {len(trips)} trips in, {on_disk} on disk")
        manifest = {"rows": on_disk, "model_version": version, "scored_at": datetime.now(UTC).isoformat()}
        (stage / "_manifest.json").write_text(json.dumps(manifest))

        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            os.replace(final, old)  # step the old day aside, whole
        try:
            os.replace(stage, final)  # publish: one rename
        except OSError:
            if old.exists() and not final.exists():
                os.replace(old, final)  # put the old day back
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(old, ignore_errors=True)
    return final


def write_file(df: pd.DataFrame, f: Path) -> None:
    """Write beside the target, then swap: a reader sees the old file or the new one, never half."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f".{f.name}.{uuid.uuid4().hex}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, f)
    finally:
        tmp.unlink(missing_ok=True)


def backfill(model, version: str, trips: pd.DataFrame) -> int:
    days = trips["pickup_at"].dt.strftime("%Y-%m-%d")
    for day, d in trips.groupby(days):
        score_day(model, version, day, d)
    return days.nunique()


def table(version: str) -> tuple[int, int, str]:
    """Rows, distinct trips, and a checksum of everything a reader would see."""
    q = f"""SELECT count(*), count(DISTINCT trip_id),
                   md5(string_agg(trip_id || ':' || predicted_min, ',' ORDER BY trip_id))
            FROM read_parquet('{OUT}/model_version={version}/pickup_date=*/*.parquet')"""
    return duckdb.sql(q).fetchall()[0]


def best(f, n: int) -> float:
    t = []
    for _ in range(n):
        s = time.perf_counter()
        f()
        t.append(time.perf_counter() - s)
    return float(np.median(t))


def throughput(model, trips: pd.DataFrame) -> dict:
    X, r = trips[AT_PICKUP], {}
    for size, n in ((1, 200), (10, 100), (100, 60), (1_000, 30), (10_000, 5), (100_000, 3)):
        s = best(lambda size=size: model.predict(X.iloc[:size]), n)
        r[str(size)] = {"ms_per_call": 1e3 * s, "us_per_trip": 1e6 * s / size, "trips_per_s": size / s}
    one = []
    for i in range(500):
        s = time.perf_counter()
        model.predict(X.iloc[i : i + 1])
        one.append(1e3 * (time.perf_counter() - s))
    r["one_trip_ms"] = {p: float(np.percentile(one, int(p[1:]))) for p in ("p50", "p95", "p99")}
    return r


def demand() -> dict:
    """How many pickups arrive, from the full raw file for May 2024, not the sample."""
    f = RAW / "yellow_tripdata_2024-05.parquet"
    where = "strftime(tpep_pickup_datetime, '%Y-%m') = '2024-05'"
    rows = duckdb.sql(f"SELECT count(*) FROM read_parquet('{f}') WHERE {where}").fetchall()[0][0]
    per_min = duckdb.sql(
        f"""SELECT count(*) n FROM read_parquet('{f}') WHERE {where}
            GROUP BY date_trunc('minute', tpep_pickup_datetime)"""
    ).df()["n"]
    return {
        "raw_trips_may": rows,
        "mean_per_s": rows / (31 * 86400),
        "peak_minute_per_s": per_min.max() / 60,
        "quietest_minute_trips": int(per_min.min()),
        "minutes_with_trips": len(per_min),
    }


def lookup(model, test: pd.DataFrame, top_share: float = 0.9) -> dict:
    """Could we skip the service and precompute an answer for every busy route and hour?"""
    tr = load(TRAIN)
    pair = ["PULocationID", "DOLocationID"]
    cols = pair + ["pu_borough", "do_borough"]
    n = tr.groupby(pair).size().sort_values(ascending=False)
    keep = n[n.cumsum() / n.sum() <= top_share].index
    routes = tr.drop_duplicates(pair).set_index(pair).loc[keep].reset_index()[cols]
    grid = routes.merge(pd.DataFrame({"hour": range(24)}), how="cross")
    grid = grid.merge(pd.DataFrame({"dow": range(7)}), how="cross")
    grid["is_weekend"] = (grid["dow"] >= 5).astype(int)
    grid["is_night"] = ((grid["hour"] >= 22) | (grid["hour"] < 6)).astype(int)
    grid["passenger_count"], grid["VendorID"], grid["month"] = 1.0, 2, 5  # the usual trip
    s = time.perf_counter()
    grid["table_min"] = model.predict(grid[AT_PICKUP])
    secs = time.perf_counter() - s
    f = ROOT / "artifacts/part11/lookup.parquet"
    key = pair + ["hour", "dow"]
    write_file(grid[key + ["table_min"]].astype("float32"), f)
    t = test.merge(grid[key + ["table_min"]], on=key, how="left")
    hit = t["table_min"].notna()
    live = pd.Series(model.predict(t[AT_PICKUP]))
    return {
        "routes": len(routes),
        "rows": len(grid),
        "seconds": secs,
        "file_mb": f.stat().st_size / 1e6,
        "test_trips_covered": hit.mean(),
        "mae_table_on_covered": (t["table_min"] - t["duration_min"])[hit].abs().mean(),
        "mae_live_on_covered": (live - t["duration_min"])[hit].abs().mean(),
        "mae_live_on_uncovered": (live - t["duration_min"])[~hit].abs().mean(),
    }


if __name__ == "__main__":
    model, version = joblib.load(MODEL), model_version()
    model.set_params(model__n_jobs=1)  # one core, so the sizing sums are per core
    may = load(TEST)
    may["trip_id"] = [f"2024-05-{i:06d}" for i in range(len(may))]

    shutil.rmtree(OUT, ignore_errors=True)  # a clean start, for the demonstration only
    shutil.rmtree(OUT.with_name(OUT.name + "_staging"), ignore_errors=True)
    s = time.perf_counter()
    days = backfill(model, version, may)
    first_s = time.perf_counter() - s
    first = table(version)
    backfill(model, version, may)  # the retry
    second = table(version)
    assert first == second and first[0] == first[1] == len(may)

    preds = duckdb.sql(f"SELECT * FROM read_parquet('{OUT}/*/*/*.parquet', hive_partitioning=true)").df()
    j = may.merge(preds, on="trip_id", validate="one_to_one")
    r = {
        "model_version": version,
        "backfill": {
            "days": days,
            "rows": first[0],
            "seconds": first_s,
            "same_after_rerun": first == second,
            "mae_test": (j["predicted_min"] - j["duration_min"]).abs().mean(),
            "mb_on_disk": sum(p.stat().st_size for p in OUT.rglob("*.parquet")) / 1e6,
        },
        "throughput_one_core": throughput(model, may),
        "demand": demand(),
        "lookup": lookup(model, may),
    }
    save_result(11, r)
    print(json.dumps(r, indent=2, default=float))
