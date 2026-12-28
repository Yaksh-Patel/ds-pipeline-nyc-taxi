"""Part 4, looking at the data: shape, target, missingness, outliers. Training months only."""

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

from taxi.data import RAW, SEED, TRAIN, load, save_result

d = load(TRAIN)
r = {"rows": len(d), "columns_in_table": d.shape[1]}

# --- the target -----------------------------------------------------------
y = d["duration_min"]
r["target"] = {
    "mean": y.mean(),
    "median": y.median(),
    "p95": y.quantile(0.95),
    "p99": y.quantile(0.99),
    "max": y.max(),
    "skew": y.skew(),
    "skew_log": np.log(y).skew(),
}

# --- one column at a time, then against the target --------------------------
r["passenger_values"] = d["passenger_count"].value_counts(dropna=False, normalize=True).rename(str).to_dict()
r["zero_passengers"] = {
    "rows": int((d["passenger_count"] == 0).sum()),
    "from_vendor_1": float((d.loc[d["passenger_count"] == 0, "VendorID"] == 1).mean()),
}
r["median_by_hour"] = d.groupby("hour")["duration_min"].median().rename(str).to_dict()
r["median_by_borough"] = d.groupby("pu_borough")["duration_min"].median().to_dict()
r["share_by_borough"] = d["pu_borough"].value_counts(normalize=True).to_dict()
r["median_by_month"] = d.groupby("month_id")["duration_min"].median().to_dict()
r["corr_hour"] = {
    "pearson": d["hour"].corr(y),
    "spearman": d["hour"].corr(y, method="spearman"),
    "range_of_hourly_medians_min": d.groupby("hour")["duration_min"].median().agg(np.ptp),
}
r["distinct"] = {
    "pickup_zones": d["PULocationID"].nunique(),
    "dropoff_zones": d["DOLocationID"].nunique(),
    "pairs": int(d.groupby(["PULocationID", "DOLocationID"]).ngroups),
}
r["duplicates"] = {
    "exact": int(d.duplicated().sum()),
    "same_time_route_duration": int(
        d.duplicated(["pickup_at", "PULocationID", "DOLocationID", "duration_min"]).sum()
    ),
}

# --- who is missing? ----------------------------------------------------------
miss = d["passenger_count"].isna()
together = ["RatecodeID", "congestion_surcharge", "airport_fee"]
r["missing"] = {
    "share": miss.mean(),
    "by_month": miss.groupby(d["month_id"]).mean().to_dict(),
    "by_hour": miss.groupby(d["hour"]).mean().rename(str).to_dict(),
    "by_borough": miss.groupby(d["pu_borough"]).mean().to_dict(),
    "same_rows_as": {c: bool((d[c].isna() == miss).all()) for c in together},
    "same_rows_as_payment_type_0": bool(((d["payment_type"] == 0) == miss).all()),
    "median_min": {"missing": y[miss].median(), "present": y[~miss].median()},
    "median_miles": {
        "missing": d.loc[miss, "trip_distance"].median(),
        "present": d.loc[~miss, "trip_distance"].median(),
    },
}
raw = duckdb.sql(f"""
    SELECT regexp_extract(filename, '\\d{{4}}-\\d{{2}}') AS month,
           avg((passenger_count IS NULL)::INT) AS missing
    FROM read_parquet('{RAW}/*.parquet', filename = true, union_by_name = true)
    GROUP BY 1 ORDER BY 1""").df()
r["missing"]["raw_by_month"] = raw.set_index("month")["missing"].to_dict()

# --- outliers: three detectors on RAW January, before any cleaning --------------
raw = duckdb.sql(
    f"""
    SELECT date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duration_min,
           trip_distance, fare_amount, PULocationID, DOLocationID
    FROM read_parquet('{RAW}/yellow_tripdata_2024-01.parquet')
    ORDER BY hash(file_row_number, {SEED}) LIMIT 100000""".replace(
        "2024-01.parquet')", "2024-01.parquet', file_row_number = true)"
    )
).df()
x = raw["duration_min"]


def iqr_flags(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return (s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))


def mad_flags(s, cut=3.5):
    med = s.median()
    mad = (s - med).abs().median()
    return (0.6745 * (s - med) / mad).abs() > cut


airport = raw["PULocationID"].isin([1, 132, 138]) | raw["DOLocationID"].isin([1, 132, 138])
absurd = (x < 1) | (x > 180)
r["outliers_raw_january"] = {
    "n": len(raw),
    "share_under_1_or_over_180": absurd.mean(),
    "max_min": x.max(),
    "over_20_hours": int((x > 1200).sum()),
    "mean": x.mean(),
    "median": x.median(),
    "z_upper_limit_min": x.mean() + 3 * x.std(),
}
pos = x > 0
flags = {
    "z_over_3": (stats.zscore(x) > 3) | (stats.zscore(x) < -3),
    "iqr": iqr_flags(x),
    "mad_3.5": mad_flags(x),
    "iqr_on_log": pd.Series(~pos).where(~pos, iqr_flags(np.log(x[pos])).reindex(x.index, fill_value=False)),
}
cols = ["duration_min", "trip_distance", "fare_amount"]
iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED, n_jobs=2).fit(raw[cols])
flags["isolation_forest_1pct"] = pd.Series(iso.predict(raw[cols]) == -1)
for k, f in flags.items():
    f = f.astype(bool)
    r["outliers_raw_january"][k] = {
        "flagged": f.mean(),
        "of_flagged_airport": airport[f].mean(),
        "of_flagged_absurd": absurd[f].mean(),
        "absurd_caught": f[absurd].mean(),
    }
r["outliers_raw_january"]["airport_share_all"] = airport.mean()
q1, q3 = x.quantile([0.25, 0.75])
r["outliers_raw_january"]["iqr_upper_fence_min"] = q3 + 1.5 * (q3 - q1)

save_result(4, {"eda": r})
print(pd.Series(r).to_string())
