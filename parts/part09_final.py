"""Part 9: the finalists, the explanation and the segment checks.

python parts/part09_final.py finalists|explain|segments
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from taxi.data import ROOT, SEED, TEST, TRAIN, VALID, load, save_result
from taxi.features import CAT, NUM
from taxi.model import FINAL_PARAMS, make_pipeline

Y = "duration_min"


def day_bootstrap(diff, day, n=2000):
    """Interval for a mean difference in absolute error, resampling whole days, not trips."""
    g = pd.DataFrame({"d": diff, "day": day}).groupby("day")["d"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(SEED).integers(0, len(g), (n, len(g)))
    means = g[i, 0].sum(1) / g[i, 1].sum(1)
    return {"mean": float(np.mean(diff)), "low": np.quantile(means, 0.025), "high": np.quantile(means, 0.975)}


def finalists():
    from catboost import CatBoostRegressor

    train, april = load(TRAIN), load(VALID)
    y, day = april[Y].to_numpy(), april["pickup_at"].dt.date
    fits, one = {}, april.head(1)
    for name, p in (("default", {}), ("tuned", FINAL_PARAMS)):
        m = make_pipeline(**p).set_params(model__n_jobs=2).fit(train, train[Y])
        fits[name] = (m, m.predict(april))
    cat = make_pipeline()
    cat.steps[-1] = ("model", CatBoostRegressor(loss_function="MAE", iterations=600, depth=8, learning_rate=0.15,
                                                random_seed=SEED, thread_count=2, verbose=0, allow_writing_files=False))  # fmt: skip
    cat.fit(train, train[Y])
    fits["catboost"] = (cat, cat.predict(april))
    err = {k: np.abs(y - p) for k, (_, p) in fits.items()}
    err["blend"] = np.abs(y - (fits["tuned"][1] + fits["catboost"][1]) / 2)
    out = {"mae": {k: e.mean() for k, e in err.items()}, "ms_one_trip": {}, "days": int(day.nunique())}
    for k, (m, _) in fits.items():
        t = []
        for _ in range(60):
            t0 = time.perf_counter()
            m.predict(one)
            t.append(time.perf_counter() - t0)
        out["ms_one_trip"][k] = 1000 * np.median(t)
    for a, b in (("tuned", "default"), ("tuned", "catboost"), ("blend", "tuned")):
        d = err[a] - err[b]
        out[f"{a}_minus_{b}"] = day_bootstrap(d, day) | {"naive_se": d.std() / len(d) ** 0.5}
    save_result(9, {"finalists": out})
    print(out)


def final_and_test():
    m = joblib.load(ROOT / "artifacts/duration_model.joblib")  # the refit on January-April
    return m.set_params(model__n_jobs=2), load(TEST)


def explain():
    import shap

    m, test = final_and_test()
    s = test.sample(1000, random_state=SEED).reset_index(drop=True)
    X = pd.DataFrame(m[:-1].transform(s), columns=NUM + CAT)
    t0 = time.perf_counter()
    ex = shap.TreeExplainer(m[-1])
    sv = ex.shap_values(X)
    secs = time.perf_counter() - t0
    base, pred = float(np.ravel(ex.expected_value)[0]), m.predict(s)
    gap = np.abs(base + sv.sum(1) - pred).max()
    glob = pd.Series(np.abs(sv).mean(0), X.columns).sort_values(ascending=False)

    rng, perm, whole = np.random.default_rng(SEED), {}, m[-1].predict(X)
    y = s[Y].to_numpy()
    for c in X:
        d = []
        for _ in range(5):
            Z = X.copy()
            Z[c] = rng.permutation(Z[c].to_numpy())
            d.append(mean_absolute_error(y, m[-1].predict(Z)) - mean_absolute_error(y, whole))
        perm[c] = np.mean(d)

    # one trip: a rush-hour airport run
    pick = s.index[
        (s.PULocationID == 132) & (s.do_borough == "Manhattan") & s.hour.between(15, 18) & (s.dow < 5)
    ][0]
    one = pd.Series(sv[pick], X.columns).sort_values(key=np.abs, ascending=False)
    trip = {"prediction": pred[pick], "actual": y[pick], "row": s.loc[pick, ["pu_zone", "hour", "dow", "DOLocationID"]].to_dict(),
            "route_median": X.loc[pick, "pair_median_min"], "miles": X.loc[pick, "pair_median_miles"], "shap": one.to_dict()}  # fmt: skip

    # partial dependence on the hour, with is_night kept consistent, and as naively done
    pdp, ice = {"careful": [], "naive": []}, []
    for h in range(24):
        Z = X.copy()
        Z["hour"] = h
        pdp["naive"].append(m[-1].predict(Z).mean())
        Z["is_night"] = int(h >= 22 or h < 6)
        p = m[-1].predict(Z)
        pdp["careful"].append(p.mean())
        ice.append(p)
    swing = np.ptp(np.array(ice), axis=0)
    save_result(9, {"explain": {"rows": len(s), "seconds": secs, "base": base, "max_additivity_gap": gap,
        "mean_abs_shap": glob.to_dict(), "permutation_mae_increase": dict(sorted(perm.items(), key=lambda t: -t[1])),
        "one_trip": trip, "pdp_hour": pdp,
        "ice_swing_minutes": {"p10": np.quantile(swing, 0.1), "p50": np.median(swing), "p90": np.quantile(swing, 0.9)}}})  # fmt: skip
    print(secs, base, gap, glob, perm, trip, pdp, np.quantile(swing, [0.1, 0.5, 0.9]), sep="\n")


def segments():
    m, test = final_and_test()
    d = m.named_steps["history"].transform(test)
    d["pred"] = m.predict(test)
    d["err"] = (
        d[Y] - d["pred"]
    )  # actual minus predicted, as in Parts 6 and 13: a plus means the model ran low
    d["abs"] = d["err"].abs()
    airport = d.PULocationID.isin([1, 132, 138]) | d.DOLocationID.isin([1, 132, 138])
    known = pd.MultiIndex.from_frame(d[["PULocationID", "DOLocationID"]]).isin(
        m.named_steps["history"].pair_.index
    )
    cuts = {
        "all": np.ones(len(d), bool), "airport": airport, "not_airport": ~airport,
        "route_seen": known, "route_rare_or_new": ~known,
        "passenger_count_missing": d.passenger_count.isna(), "passenger_count_present": d.passenger_count.notna(),
        "night_22_06": d.is_night == 1, "weekday_15_19": (d.dow < 5) & d.hour.between(15, 18),
    } | {f"pickup_{b}": d.pu_borough == b for b in ("Manhattan", "Queens", "Brooklyn", "Bronx")}  # fmt: skip
    out = {k: {"trips": int(np.sum(c)), "median_min": d.loc[c, Y].median(), "mae": d.loc[c, "abs"].mean(),
               "mae_route_median": (d.loc[c, "pair_median_min"] - d.loc[c, Y]).abs().mean(),
               "bias": d.loc[c, "err"].mean(), "median_err": d.loc[c, "err"].median(), "within_5_min": (d.loc[c, "abs"] <= 5).mean()} for k, c in cuts.items()}  # fmt: skip
    april = load(VALID)  # was this model's bias there on the validation month? use the train-only fit
    tr = load(TRAIN)
    a = make_pipeline(**FINAL_PARAMS).set_params(model__n_jobs=2).fit(tr, tr[Y]).predict(april)
    a = april[Y] - a  # actual minus predicted
    save_result(9, {"april_bias": {"mean": a.mean(), "median": a.median()}})
    save_result(
        9,
        {
            "segments_test": out,
            "abs_err_p90": d["abs"].quantile(0.9),
            "r2": 1 - (d.err**2).sum() / ((d[Y] - d[Y].mean()) ** 2).sum(),
            "rmse": (d.err**2).mean() ** 0.5,
        },
    )
    print(pd.DataFrame(out).T.round(3).to_string(), a.mean(), a.median())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
