"""Part 5, first half: build features and measure what each group is worth.

Needs the TLC zone shapes (1 MB) as well as the trip files. `python -m taxi.download`
fetches both, and puts the shapes at data/raw/taxi_zones/taxi_zones.zip.
DuckDB fetches its own `spatial` extension the first time.

The post quotes validation (April) numbers only. The test (May) figures this script also
saves are for the record: no feature was chosen on them.
"""

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)

from taxi.data import RAW, ROOT, SEED, TEST, TRAIN, VALID, save_result, splits
from taxi.features import CAT, NUM, ZonePairHistory

SHAPES = RAW / "taxi_zones/taxi_zones.zip"
if not SHAPES.exists():
    raise SystemExit(
        f"Zone shapes not found at {SHAPES}. Run `python -m taxi.download` first; it fetches them."
    )

Y = "duration_min"
R: dict = {}
tr, va, te = splits()
hist = ZonePairHistory().fit(tr)
trh, vah, teh = (hist.transform(d) for d in (tr, va, te))


# ---------------------------------------------------------------- 1. the clock
def add_clock(d):
    a = 2 * np.pi * d["hour"] / 24
    return d.assign(hour_sin=np.sin(a), hour_cos=np.cos(a))


def linear(hour_step, extra=("pair_median_min",)):
    cols = [("h", hour_step[0], hour_step[1])] if hour_step else []
    return make_pipeline(ColumnTransformer(cols + [("x", StandardScaler(), list(extra))]), LinearRegression())


periodic = SplineTransformer(
    degree=3, knots=np.linspace(0, 24, 9).reshape(-1, 1), extrapolation="periodic", include_bias=False
)
clock = {
    "no hour": None,
    "hour as a number": (StandardScaler(), ["hour"]),
    "one sin/cos pair": ("passthrough", ["hour_sin", "hour_cos"]),
    "periodic spline, 8 columns": (periodic, ["hour"]),
    "one-hot, 24 columns": (OneHotEncoder(), ["hour"]),
}
R["clock_linear_valid"] = {}
for name, step in clock.items():
    m = linear(step).fit(add_clock(trh), trh[Y])
    p = m.predict(add_clock(vah))
    R["clock_linear_valid"][name] = {
        "mae": mean_absolute_error(vah[Y], p),
        "rmse": root_mean_squared_error(vah[Y], p),
    }

trc = add_clock(trh)
over = trc[Y] - trc["pair_median_min"]  # minutes above the route's usual
R["over_usual_by_hour"] = {"mean": over.groupby(trh["hour"]).mean().tolist()}
hours = add_clock(pd.DataFrame({"hour": range(24)}))
for name, cols in (("line", ["hour"]), ("sin_cos", ["hour_sin", "hour_cos"])):
    R["over_usual_by_hour"][name] = LinearRegression().fit(trc[cols], over).predict(hours[cols]).tolist()


def fit_lgb(a, cols, cats=(), seed=SEED, **kw):
    pre = ColumnTransformer(
        [
            ("num", "passthrough", [c for c in cols if c not in cats]),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
                ),
                [c for c in cols if c in cats],
            ),
        ]
    )
    m = lgb.LGBMRegressor(objective="l1", random_state=seed, n_jobs=2, verbose=-1, **kw)
    return make_pipeline(pre, m).fit(a, a[Y])


shared = NUM + CAT
vac = add_clock(vah)
swap = [c for c in shared if c != "hour"] + ["hour_sin", "hour_cos"]
R["clock_lightgbm_valid_mae"] = {
    "hour as a number": mean_absolute_error(vac[Y], fit_lgb(trc, shared, CAT).predict(vac)),
    "sin/cos instead": mean_absolute_error(vac[Y], fit_lgb(trc, swap, CAT).predict(vac)),
}

# ---------------------------------------------------------------- 2. shapes and interactions
shape = {
    "straight line": StandardScaler(),
    "10 quantile bins": KBinsDiscretizer(
        10, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf", random_state=SEED
    ),
    "degree-3 polynomial": make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False)),
    "cubic spline, 6 knots": SplineTransformer(n_knots=6, degree=3, knots="quantile"),
}
R["miles_shape_linear_valid_rmse"] = {}
for name, step in shape.items():
    m = make_pipeline(ColumnTransformer([("m", step, ["pair_median_miles"])]), LinearRegression())
    p = m.fit(trh, trh[Y]).predict(vah)
    R["miles_shape_linear_valid_rmse"][name] = root_mean_squared_error(vah[Y], p)

hour_ohe = ("h", OneHotEncoder(), ["hour", "is_weekend"])
base = ColumnTransformer([hour_ohe, ("x", StandardScaler(), ["pair_median_min"])])
plain = make_pipeline(base, Ridge(1.0))
crossed = make_pipeline(base, PolynomialFeatures(2, interaction_only=True, include_bias=False), Ridge(1.0))
R["interaction_ridge_valid"] = {}
for name, m in (("additive", plain), ("with interactions", crossed)):
    p = m.fit(trh, trh[Y]).predict(vah)
    R["interaction_ridge_valid"][name] = {
        "columns": int(m[-1].n_features_in_),
        "mae": mean_absolute_error(vah[Y], p),
        "rmse": root_mean_squared_error(vah[Y], p),
    }
R["poly_columns"] = {
    f"{n} inputs, degree {d}": int(
        PolynomialFeatures(d, include_bias=False).fit(np.zeros((1, n))).n_output_features_
    )
    for n in (10, 50)
    for d in (2, 3)
}

jfk = tr[tr["PULocationID"] == 132]
R["facts"] = {
    "top_mile_bin_starts_at": float(trh["pair_median_miles"].quantile(0.9)),
    "jfk_median_min": float(jfk[Y].median()),
    "jfk_share_to_manhattan": float((jfk["do_borough"] == "Manhattan").mean()),
}

# ---------------------------------------------------------------- 3. history, and the row inside it
KEYS = ["PULocationID", "DOLocationID"]
n_pair = tr.groupby(KEYS)[Y].transform("size")
R["pairs"] = {
    "distinct_train": int(tr.groupby(KEYS).ngroups),
    "pairs_seen_once": int((tr.groupby(KEYS).size() == 1).sum()),
    "train_rows_in_pairs_under_5": float((n_pair < 5).mean()),
    "train_rows_in_pairs_seen_once": float((n_pair == 1).mean()),
    "valid_rows_without_pair_history": float(
        1 - va.join(hist.pair_, on=KEYS)["pair_median_min"].notna().mean()
    ),
}


def out_of_fold(d, min_trips, k=5):
    """Each training row gets history learned from the other folds only."""
    parts = []
    for fit_ix, use_ix in KFold(k, shuffle=True, random_state=SEED).split(d):
        parts.append(ZonePairHistory(min_trips).fit(d.iloc[fit_ix]).transform(d.iloc[use_ix]))
    return pd.concat(parts).sort_index()


R["self_inclusion"] = {}
for mt in (1, 5):
    h = ZonePairHistory(mt).fit(tr)
    v = h.transform(va)
    for how, t in (("in-sample", h.transform(tr)), ("out-of-fold", out_of_fold(tr, mt))):
        m = fit_lgb(t, shared, CAT)
        R["self_inclusion"][f"min_trips={mt}, {how}"] = {
            "feature_mae_train": mean_absolute_error(t[Y], t["pair_median_min"]),
            "feature_mae_valid": mean_absolute_error(v[Y], v["pair_median_min"]),
            "model_mae_train": mean_absolute_error(t[Y], m.predict(t)),
            "model_mae_valid": mean_absolute_error(v[Y], m.predict(v)),
        }

# ---------------------------------------------------------------- 4. zone centroids
con = duckdb.connect()
con.sql("INSTALL spatial; LOAD spatial")
zones = (
    con.sql(f"""
    SELECT LocationID, avg(ST_X(c)) AS x, avg(ST_Y(c)) AS y   -- feet, New York state plane
    FROM (SELECT LocationID, ST_Centroid(geom) AS c
          FROM ST_Read('/vsizip/{SHAPES}/taxi_zones/taxi_zones.shp'))
    GROUP BY LocationID""")
    .df()
    .astype({"LocationID": "int64"})
    .set_index("LocationID")
)


def add_geo(d):
    pu, do = zones.reindex(d["PULocationID"]).to_numpy(), zones.reindex(d["DOLocationID"]).to_numpy()
    dx, dy = ((do - pu) / 5280).T  # feet to miles
    return d.assign(
        geo_miles=np.hypot(dx, dy),
        geo_bearing=np.degrees(np.arctan2(dx, dy)) % 360,
        pu_x=pu[:, 0],
        pu_y=pu[:, 1],
        do_x=do[:, 0],
        do_y=do[:, 1],
    )


GEO = ["geo_miles", "geo_bearing", "pu_x", "pu_y", "do_x", "do_y"]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


R["haversine_example_miles"] = float(haversine_miles(40.7580, -73.9855, 40.6413, -73.7781))
g = add_geo(trh)
R["geo_vs_metered"] = {
    "spearman_train": float(g["geo_miles"].corr(g["trip_distance"], method="spearman")),
    "rows_without_shape": float(g["geo_miles"].isna().mean()),
}

# ---------------------------------------------------------------- 5. traffic in the last hour
months = ", ".join(f"'{RAW}/yellow_tripdata_{m}.parquet'" for m in TRAIN + VALID + TEST)
blocks = (
    con.sql(f"""
    SELECT time_bucket(INTERVAL 15 minutes, tpep_dropoff_datetime) AS block,
           sum(date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0) AS minutes,
           sum(trip_distance) AS miles, count(*) AS trips
    FROM read_parquet([{months}], union_by_name = true)
    WHERE tpep_dropoff_datetime BETWEEN '2024-01-01' AND '2024-06-01'
      AND trip_distance > 0 AND trip_distance < 100 AND fare_amount > 0 AND total_amount > 0
      AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) BETWEEN 60 AND 10800
    GROUP BY 1 ORDER BY 1""")
    .df()
    .set_index("block")
    .asfreq("15min")
)
hour_sum = blocks[["minutes", "miles"]].rolling(4, min_periods=4).sum()
pace = pd.DataFrame({"pace_last_hour": hour_sum["minutes"] / hour_sum["miles"]})
pace["known_at"] = pace.index + pd.Timedelta("15min")  # a block is complete when it ends
pace = pace.dropna().reset_index(drop=True)
R["pace_minutes_per_mile"] = pace["pace_last_hour"].quantile([0.05, 0.5, 0.95]).to_dict()


def add_pace(d, shift="0min", name="pace_last_hour"):
    """Point-in-time join: the newest value already known at pickup. A negative shift cheats."""
    p = pace.assign(known_at=pace["known_at"] + pd.Timedelta(shift)).rename(columns={"pace_last_hour": name})
    p["known_at"] = p["known_at"].astype(d["pickup_at"].dtype)
    left = d[["pickup_at"]].reset_index().sort_values("pickup_at")
    j = pd.merge_asof(left, p, left_on="pickup_at", right_on="known_at", direction="backward")
    return d.assign(**{name: j.set_index("index")[name]})


frames = []
for d in (trh, vah, teh):
    d = add_pace(add_geo(d))
    d = add_pace(d, "-60min", "pace_next_hour")  # WRONG on purpose: about an hour in the future
    frames.append(d)
trf, vaf, tef = frames
CACHE = ROOT / "artifacts/part05"  # part05_selection.py starts from these
CACHE.mkdir(parents=True, exist_ok=True)
for name, d in zip(("train", "valid", "test"), frames):
    d.to_parquet(CACHE / f"{name}.parquet")

CAL = ["hour", "dow", "is_weekend", "is_night"]
HIST = ["pair_median_min", "pair_median_miles", "pu_median_min", "do_median_min"]
steps = {
    "zones and boroughs": CAT + ["passenger_count"],
    "+ calendar": CAT + ["passenger_count"] + CAL,
    "+ route history (the shared set)": shared,
    "+ zone geometry": shared + GEO,
    "+ pace in the last hour": shared + GEO + ["pace_last_hour"],
    "leaky: pace in the next hour": shared + GEO + ["pace_next_hour"],
}
R["ablation_lightgbm"] = {}
for name, cols in steps.items():
    m = fit_lgb(trf, cols, CAT)
    R["ablation_lightgbm"][name] = {
        "features": len(cols),
        "valid": mean_absolute_error(vaf[Y], m.predict(vaf)),
        "test": mean_absolute_error(tef[Y], m.predict(tef)),
    }
m = fit_lgb(trf, shared + ["pace_last_hour"], CAT)
R["shared_plus_pace_only"] = {
    k: mean_absolute_error(d[Y], m.predict(d)) for k, d in (("valid", vaf), ("test", tef))
}

# ---------------------------------------------------------------- 6. text: the zone names
zone_names = con.sql(f"SELECT LocationID, Zone FROM read_csv('{RAW}/taxi_zone_lookup.csv')").df().dropna()
tf = TfidfVectorizer(ngram_range=(1, 2)).fit(zone_names["Zone"])
M = tf.transform(zone_names["Zone"])
q = (M @ tf.transform(["East Harlem"]).T).toarray().ravel()
top = np.argsort(-q)[:4]
R["tfidf"] = {
    "shape": list(M.shape),
    "nonzero_share": M.nnz / np.prod(M.shape),
    "nearest_to_East_Harlem": {zone_names["Zone"].iloc[i]: float(q[i]) for i in top},
}

# ---------------------------------------------------------------- 7. a series: hourly pickups
s = (
    con.sql(f"""
    SELECT date_trunc('hour', tpep_pickup_datetime) AS t, count(*) AS trips
    FROM read_parquet([{months}], union_by_name = true)
    WHERE tpep_pickup_datetime >= '2024-01-01' AND tpep_pickup_datetime < '2024-05-01'
    GROUP BY 1 ORDER BY 1""")
    .df()
    .set_index("t")["trips"]
    .asfreq("h")
    .fillna(0)
)
f = pd.DataFrame({"y": s})
for k in (1, 2, 24, 168):
    f[f"lag_{k}"] = s.shift(k)
f["mean_3h"] = s.shift(1).rolling(3).mean()
f["mean_3h_leaky"] = s.rolling(3).mean()  # WRONG on purpose: includes the hour being predicted
f = f.dropna()
a, b = f[f.index < "2024-04-01"], f[f.index >= "2024-04-01"]
LAGS = ["lag_1", "lag_2", "lag_24", "lag_168"]
sets = {
    "lag_168 only": ["lag_168"],
    "four lags": LAGS,
    "four lags + shifted 3h mean": LAGS + ["mean_3h"],
    "four lags + unshifted 3h mean": LAGS + ["mean_3h_leaky"],
}
R["hourly_demand_april_mae"] = {"same hour last week, no model": mean_absolute_error(b["y"], b["lag_168"])}
for name, cols in sets.items():
    m = LinearRegression().fit(a[cols], a["y"])
    R["hourly_demand_april_mae"][name] = mean_absolute_error(b["y"], m.predict(b[cols]))
R["hourly_demand_april_mean"] = float(b["y"].mean())

if __name__ == "__main__":
    import json

    save_result(5, {"features": R})
    print(json.dumps(R, indent=1, default=float))
