"""Part 13b: congestion pricing on the raw files, a classifier without labels, cluster drift.

python parts/part13_more.py
"""

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from taxi.data import RAW, ROOT, SEED, TRAIN, VALID, load, save_result
from taxi.features import NUM, ZonePairHistory, is_late
from taxi.model import FINAL_PARAMS, make_pipeline

con = duckdb.connect()
con.execute("SET threads=2")


def raw(month):
    return f"read_parquet('{RAW}/yellow_tripdata_{month}.parquet')"


CLEAN = """trip_distance > 0 AND trip_distance < 100 AND fare_amount > 0 AND total_amount > 0
  AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) BETWEEN 60 AND 10800"""


def congestion(clean=CLEAN):
    """Same three full weeks of January, 2024 and 2025, with the mix of routes held fixed."""
    zones = con.sql(f"""
        SELECT PULocationID z FROM {raw("2025-01")}
        WHERE PULocationID = DOLocationID AND tpep_pickup_datetime >= '2025-01-06' AND {clean}
        GROUP BY 1 HAVING count(*) >= 30 AND avg((cbd_congestion_fee > 0)::int) > 0.5""").df()
    con.register("zones", zones)
    q = " UNION ALL ".join(
        f"""SELECT {y} AS yr, PULocationID pu, DOLocationID d_o,
            date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS mins,
            trip_distance AS miles
        FROM {raw(f"{y}-01")} WHERE tpep_pickup_datetime >= '{a}' AND tpep_pickup_datetime < '{b}' AND {clean}"""
        for y, a, b in ((2024, "2024-01-08", "2024-01-29"), (2025, "2025-01-06", "2025-01-27"))
    )
    pairs = con.sql(f"""
        SELECT pu, d_o, yr, count(*) n, avg(mins) mins, avg(miles) miles,
          (pu IN (SELECT z FROM zones))::int + (d_o IN (SELECT z FROM zones))::int AS ends_inside
        FROM ({q}) GROUP BY ALL""").df()
    w = pairs.pivot_table(
        index=["pu", "d_o", "ends_inside"], columns="yr", values=["n", "mins", "miles"]
    ).dropna()
    w = w[(w["n"] >= 30).all(axis=1)].reset_index(level="ends_inside")
    res = {"zones_inside": len(zones)}
    for k, name in ((2, "both ends inside"), (1, "one end inside"), (0, "neither end inside")):
        g = w[w["ends_inside"] == k]
        wt = g["n"][2024]
        a, b = np.average(g["mins"][2024], weights=wt), np.average(g["mins"][2025], weights=wt)
        res[name] = {
            "pairs": len(g),
            "trips_2024": int(wt.sum()),
            "trips_2025": int(g["n"][2025].sum()),
            "mins_2024": a,
            "mins_2025": b,
            "change_pct": 100 * (b / a - 1),
            "mph_2024": 60 * np.average(g["miles"][2024], weights=wt) / a,
            "mph_2025": 60 * np.average(g["miles"][2025], weights=wt) / b,
        }
    res["_zones"] = [int(z) for z in zones.z]
    return res


def toll_and_model(zones):
    """Signed error by area. Two views: a model that saw neither January, and the shipped one."""
    neither = make_pipeline(**FINAL_PARAMS).set_params(model__n_jobs=2)
    d = load(["2024-02", "2024-03", "2024-04"])
    neither.fit(d, d["duration_min"])
    shipped = joblib.load(ROOT / "artifacts/duration_model.joblib").set_params(model__n_jobs=2)
    j24, j25 = load(["2024-01"]), load(["2025-01"])
    full = {
        "2024": j24[(j24.pickup_at >= "2024-01-08") & (j24.pickup_at < "2024-01-29")],
        "2025": j25[(j25.pickup_at >= "2025-01-06") & (j25.pickup_at < "2025-01-27")],
    }
    res = {"neither_january": {}, "shipped_jan25": {}}
    for y, t in full.items():
        e = t.duration_min - neither.predict(t)
        ends = t.PULocationID.isin(zones).astype(int) + t.DOLocationID.isin(zones).astype(int)
        res["neither_january"][y] = {
            int(k): {"n": len(v), "bias": v.mean(), "mae": v.abs().mean()} for k, v in e.groupby(ends)
        }
    e = j25.duration_min - shipped.predict(j25)
    after = np.where(j25.pickup_at >= "2025-01-05", "from_5_jan", "1_to_4_jan")
    ends = j25.PULocationID.isin(zones).astype(int) + j25.DOLocationID.isin(zones).astype(int)
    res["shipped_jan25"] = {
        f"{a}|{k}": {"n": len(v), "bias": v.mean(), "mae": v.abs().mean()}
        for (a, k), v in e.groupby([after, ends])
    }
    return res


def ece(y, p, bins=10):
    b = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = (
        pd.DataFrame({"y": y, "p": p, "b": b})
        .groupby("b")
        .agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    )
    return float((g.n * (g.y - g.p).abs()).sum() / g.n.sum())


def expected_auc(p):
    """CBPE: treat calibrated p as fractional labels and read the AUC they imply."""
    p = np.sort(p)[::-1]
    tpr, fpr = np.r_[0, np.cumsum(p)] / p.sum(), np.r_[0, np.cumsum(1 - p)] / (1 - p).sum()
    return float(np.trapezoid(tpr, fpr))


def classifier():
    tr, va = load(TRAIN), load(VALID)
    hist = ZonePairHistory().fit(tr)
    X = NUM + ["PULocationID", "DOLocationID"]
    a, v = hist.transform(tr), hist.transform(va)
    clf = lgb.LGBMClassifier(
        n_estimators=200, num_leaves=31, learning_rate=0.05, n_jobs=2, verbose=-1, random_state=SEED
    )
    clf.fit(a[X], is_late(a))
    iso = IsotonicRegression(out_of_bounds="clip").fit(clf.predict_proba(v[X])[:, 1], is_late(v))
    res = {"train_base_rate": is_late(a).mean(), "valid_base_rate": is_late(v).mean()}
    for m in ("2024-05", "2024-06", "2025-01"):
        d = hist.transform(load([m]))
        y, p = is_late(d).to_numpy(), iso.predict(clf.predict_proba(d[X])[:, 1])
        t = 0.3
        res[m] = {
            "base_rate": y.mean(),
            "mean_prob": p.mean(),
            "ece": ece(y, p),
            "brier": ((y - p) ** 2).mean(),
            "auc": roc_auc_score(y, p),
            "cbpe_auc": expected_auc(p),
            "flagged": (p >= t).mean(),
            "precision": y[p >= t].mean(),
            "cbpe_precision": p[p >= t].mean(),
            "recall": y[p >= t].sum() / y.sum(),
        }
    return res


def profiles(month):
    d = con.sql(f"""SELECT PULocationID z, hour(tpep_pickup_datetime) h, count(*) n
        FROM {raw(month)} WHERE strftime(tpep_pickup_datetime, '%Y-%m') = '{month}' AND {CLEAN} GROUP BY ALL""").df()
    t = d.pivot(index="z", columns="h", values="n").reindex(columns=range(24)).fillna(0)
    t = t[t.sum(axis=1) >= 500]
    return t.div(t.sum(axis=1), axis=0)


def clusters(k=4):
    train = {m: profiles(m) for m in TRAIN}
    first = pd.concat(train).groupby(level=1).mean()
    mu, sd = first.mean(), first.std()
    km = KMeans(k, n_init=20, random_state=SEED).fit(((first - mu) / sd).to_numpy())
    # the alarm line comes from ordinary months: 95th percentile of single-month distances

    def dist(t):
        return km.transform(((t - mu) / sd).to_numpy()).min(axis=1)

    line = float(np.quantile(np.concatenate([dist(t) for t in train.values()]), 0.95))
    lab0 = pd.Series(km.labels_, first.index)
    res = {"k": k, "line": line}
    for m in (*TRAIN, "2024-06", "2025-01"):
        t = profiles(m)
        lab = pd.Series(km.predict(((t - mu) / sd).to_numpy()), t.index)
        both = lab.index.intersection(lab0.index)
        res[m] = {
            "zones": len(t),
            "sizes": [int((lab == c).sum()) for c in range(k)],
            "mean_distance": dist(t).mean(),
            "share_beyond_line": (dist(t) > line).mean(),
            "changed_cluster": (lab[both] != lab0[both]).mean(),
        }
    return res


if __name__ == "__main__":
    c = congestion()
    save_result(13, {"congestion": c, "toll_and_model": toll_and_model(c["_zones"])})
    save_result(13, {"classifier": classifier(), "clusters": clusters()})
