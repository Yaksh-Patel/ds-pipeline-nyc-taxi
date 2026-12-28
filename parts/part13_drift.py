"""Part 13a: drift, live performance and retraining for the final duration model.

python parts/part13_drift.py     # a few minutes; writes results/part13.json
"""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from taxi.data import ROOT, SEED, TRAIN, VALID, load, save_result
from taxi.model import FINAL_PARAMS, make_pipeline

Y = "duration_min"
REF_MONTHS = TRAIN + VALID  # what the shipped model was fitted on
LIVE = ["2024-05", "2024-06", "2025-01"]


# ---------------------------------------------------------------- drift scores
def psi(ref, cur, bins=10, eps=1e-4):
    """Population stability index. Numeric: reference quantile bins. Missing is its own bin."""
    ref, cur = pd.Series(ref), pd.Series(cur)
    if ref.dtype == object or str(ref.dtype) in ("category", "str", "string"):
        a, b = ref.value_counts(normalize=True), cur.value_counts(normalize=True)
        a, b = a.align(b, fill_value=0)
    else:
        edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        a = pd.cut(ref, edges).value_counts(normalize=True, dropna=False, sort=False)
        b = pd.cut(cur, edges).value_counts(normalize=True, dropna=False, sort=False)
        a, b = a.align(b, fill_value=0)
    a, b = a.clip(lower=eps), b.clip(lower=eps)
    return float(((b - a) * np.log(b / a)).sum())


def js_distance(ref, cur, bins=30):
    """Square root of the Jensen-Shannon divergence, base 2: 0 = identical, 1 = no overlap."""
    edges = np.unique(np.nanquantile(np.r_[ref, cur], np.linspace(0, 1, bins + 1)))
    p, _ = np.histogram(ref, edges)
    q, _ = np.histogram(cur, edges)
    return float(jensenshannon(p, q, base=2))


def numeric_drift(ref, cur):
    r, c = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    ks = stats.ks_2samp(r, c)
    return {
        "psi": psi(ref, cur),
        "ks": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "wasserstein": float(stats.wasserstein_distance(r, c)),
        "wasserstein_over_sd": float(stats.wasserstein_distance(r, c) / r.std()),
        "js": js_distance(r, c),
    }


def categorical_drift(ref, cur):
    ref, cur = ref.fillna(-1).astype(int).astype(str), cur.fillna(-1).astype(int).astype(str)
    table = pd.crosstab(np.r_[ref, cur], np.r_[np.zeros(len(ref)), np.ones(len(cur))])
    chi = stats.chi2_contingency(table)
    return {
        "psi": psi(ref, cur),
        "chi2_p": float(chi.pvalue),
        "cramers_v": float(np.sqrt(chi.statistic / table.to_numpy().sum())),
        "unseen_share": float((~cur.isin(ref.unique())).mean()),
    }


def scores(d, pred, base):
    e = d[Y] - pred
    return {
        "n": len(d),
        "mean_minutes": d[Y].mean(),
        "mae": e.abs().mean(),
        "bias": e.mean(),
        "mae_route_median": (d[Y] - base).abs().mean(),
        "skill": 1 - e.abs().mean() / (d[Y] - base).abs().mean(),
    }


def week_start(d):
    return d["pickup_at"].dt.normalize() - pd.to_timedelta(d["dow"], unit="D")


def fit(d):
    return make_pipeline(**FINAL_PARAMS).set_params(model__n_jobs=2).fit(d, d[Y])


def compare(models, test, seed=SEED):
    """MAE of each candidate against the first, with a bootstrap that resamples whole days."""
    rng = np.random.default_rng(seed)
    ae = {k: (test[Y] - m.predict(test)).abs().to_numpy() for k, m in models.items()}
    first, day = next(iter(ae)), test.pickup_at.dt.day.to_numpy()
    days, res = np.unique(day), {}
    for name, a in ae.items():
        g = pd.Series(a - ae[first]).groupby(day).agg(["sum", "size"])
        boot = []
        for _ in range(2000):
            s = g.loc[rng.choice(days, len(days))]
            boot.append(s["sum"].sum() / s["size"].sum())
        lo, hi = np.quantile(boot, [0.025, 0.975])
        res[name] = {"mae": a.mean(), "diff": (a - ae[first]).mean(), "lo": lo, "hi": hi}
    return res


def main():
    out = {}
    model = joblib.load(ROOT / "artifacts/duration_model.joblib").set_params(model__n_jobs=2)
    history = model.named_steps["history"]

    def enrich(d):
        o = history.transform(d)
        o["pred"] = model.predict(d)
        return o

    ref = enrich(load(REF_MONTHS))
    live = {m: enrich(load([m])) for m in LIVE}

    # ------------------------------------------------ 1. performance over time
    out["by_month"] = {m: scores(d, d.pred, d.pair_median_min) for m, d in live.items()}
    # the same scores on the months the model was fitted on: in-sample, so MAE flatters, but the
    # signed error shows where the season already stood when training stopped
    out["by_training_month"] = {m: scores(d, d.pred, d.pair_median_min) for m, d in ref.groupby("month_id")}
    out["by_week"] = {}
    for m, d in live.items():
        for w, g in d.groupby(week_start(d)):
            if len(g) >= 8000:
                out["by_week"][f"{w:%Y-%m-%d}|{m}"] = scores(g, g.pred, g.pair_median_min)

    # ------------------------------------------------ 2. input drift, month by month
    num = ["pair_median_min", "pair_median_miles", "hour", "pred", Y]
    cat = ["passenger_count", "PULocationID", "VendorID"]
    out["drift"] = {
        m: {c: numeric_drift(ref[c], d[c]) for c in num} | {c: categorical_drift(ref[c], d[c]) for c in cat}
        for m, d in live.items()
    }
    out["drift_missing_passenger"] = {
        "reference": ref.passenger_count.isna().mean(),
        **{m: d.passenger_count.isna().mean() for m, d in live.items()},
    }
    out["vendors"] = {
        "reference": ref.VendorID.value_counts(normalize=True).to_dict(),
        **{m: d.VendorID.value_counts(normalize=True).to_dict() for m, d in live.items()},
    }

    # what a normal week looks like: each reference week against the whole reference
    weekly = {c: [] for c in ["pair_median_min", "pair_median_miles", "hour", "pred", Y]}
    weekly |= {"passenger_count": [], "PULocationID": []}
    for _, g in ref.groupby(week_start(ref)):
        if len(g) >= 8000:
            for c in weekly:
                r, x = (ref[c], g[c]) if c not in cat else (ref[c].astype(str), g[c].astype(str))
                weekly[c].append(psi(r, x))
    out["psi_normal_weeks"] = {
        c: {"weeks": len(v), "median": np.median(v), "max": max(v)} for c, v in weekly.items()
    }

    jan = live["2025-01"]
    out["psi_bins_pred_jan25"] = {b: psi(ref.pred, jan.pred, b) for b in (5, 10, 20, 50, 200)}
    rng = np.random.default_rng(SEED)
    r = ref.pred.to_numpy()
    out["psi_same_distribution"] = {
        n: float(np.mean([psi(r, rng.choice(r, n)) for _ in range(40)])) for n in (100, 200, 1000, 10000)
    }
    out["ks_p_by_n"] = {}
    may = live["2024-05"].pair_median_min.to_numpy()
    q = ref.pair_median_min.to_numpy()
    for n in (500, 5000, 50000, 100000):
        t = [stats.ks_2samp(rng.choice(q, n, False), rng.choice(may, n, False)) for _ in range(20)]
        out["ks_p_by_n"][n] = {
            "ks": np.median([x.statistic for x in t]),
            "p": np.median([x.pvalue for x in t]),
        }

    # one classifier asked "reference or live?"; AUC 0.5 = cannot tell them apart
    out["domain_classifier"] = {}
    cols = ["PULocationID", "DOLocationID", "VendorID", "passenger_count", "hour", "dow"]
    for m, d in live.items():
        a = pd.concat([ref.sample(30000, random_state=SEED), d.sample(30000, random_state=SEED)])
        lab = np.r_[np.zeros(30000), np.ones(30000)]
        res = {}
        for name, use in (
            ("all", cols),
            ("places_and_time", ["PULocationID", "DOLocationID", "hour", "dow"]),
        ):
            clf = lgb.LGBMClassifier(n_estimators=150, num_leaves=31, n_jobs=2, verbose=-1)
            p = cross_val_predict(clf, a[use], lab, cv=3, method="predict_proba")[:, 1]
            res[name] = roc_auc_score(lab, p)
            clf.set_params(importance_type="gain").fit(a[use], lab)
            res[name + "_top"] = use[int(np.argmax(clf.feature_importances_))]
        out["domain_classifier"][m] = res

    # ------------------------------------------------ 3. estimate error before labels exist
    # The error model learns |error| from May, the first live month with labels.
    X = [c for c in model.named_steps["columns"].transformers_[0][2]] + [
        "PULocationID",
        "DOLocationID",
        "pred",
    ]
    m5 = live["2024-05"]
    err = lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=0.05, n_jobs=2, verbose=-1)
    err.fit(m5[X], (m5[Y] - m5.pred).abs())
    out["dle"] = {
        m: {"estimated_mae": err.predict(live[m][X]).mean(), "realised_mae": out["by_month"][m]["mae"]}
        for m in ("2024-06", "2025-01")
    }

    # ------------------------------------------------ 4. is it January, or is it 2025?
    # A model that saw neither January, scored on both.
    jan24 = load(["2024-01"])
    feb_apr = fit(load(["2024-02", "2024-03", "2024-04"]))
    base = feb_apr.named_steps["history"]
    out["two_januaries"] = {}
    for name, d in (("2024-01", jan24), ("2025-01", load(["2025-01"]))):
        out["two_januaries"][name] = scores(d, feb_apr.predict(d), base.transform(d)["pair_median_min"])

    # ------------------------------------------------ 5. would retraining have helped?
    both = load(["2025-01"])
    early, late = both[both.pickup_at < "2025-01-15"], both[both.pickup_at >= "2025-01-18"]
    windows = {
        "shipped: Jan-Apr 2024": None,
        "expanding: Jan-Jun 2024": load(REF_MONTHS + ["2024-05", "2024-06"]),
        "recent window: Apr-Jun 2024": load(["2024-04", "2024-05", "2024-06"]),
        "same season: Jan 2024 only": jan24,
        "fresh only: 1-14 Jan 2025": early,
        "Jan 2024 + 1-14 Jan 2025": pd.concat([jan24, early]),
        "expanding + 1-14 Jan 2025": pd.concat([load(REF_MONTHS + ["2024-05", "2024-06"]), early]),
    }
    out["retrain"] = compare({k: model if d is None else fit(d) for k, d in windows.items()}, late)
    for k, d in windows.items():
        out["retrain"][k]["rows"] = 400000 if d is None else len(d)
    out["retrain_test_rows"] = len(late)

    june = load(["2024-06"])
    out["retrain_june"] = compare(
        {
            "shipped: Jan-Apr 2024": model,
            "expanding: Jan-May 2024": fit(load(REF_MONTHS + ["2024-05"])),
            "recent window: Mar-May 2024": fit(load(["2024-03", "2024-04", "2024-05"])),
            "newest only: May 2024": fit(load(["2024-05"])),
        },
        june,
    )

    # ------------------------------------------------ 6. replay alert rules on every live week
    inputs = ["pair_median_min", "pair_median_miles", "hour"]
    rules = dict.fromkeys(
        ["ks_p_below_0.05", "psi_above_0.1", "psi_weekday_above_0.1", "abs_bias_above_1", "skill_below_0.15"],
        0,
    )
    weeks = []
    for m, d in live.items():
        for w, g in d.groupby(week_start(d)):
            if len(g) < 8000:
                continue
            sc = out["by_week"][f"{w:%Y-%m-%d}|{m}"]
            fired = {
                "ks_p_below_0.05": any(stats.ks_2samp(ref[c], g[c]).pvalue < 0.05 for c in inputs),
                "psi_above_0.1": any(psi(ref[c], g[c]) > 0.1 for c in inputs),
                "psi_weekday_above_0.1": psi(ref["dow"], g["dow"]) > 0.1,
                "abs_bias_above_1": abs(sc["bias"]) > 1,
                "skill_below_0.15": sc["skill"] < 0.15,
            }
            weeks.append(f"{w:%Y-%m-%d}")
            out["by_week"][f"{w:%Y-%m-%d}|{m}"]["max_input_psi"] = max(psi(ref[c], g[c]) for c in inputs)
            sc["days"], sc["weekday_psi"] = g.dow.nunique(), psi(ref["dow"], g["dow"])
            for k, v in fired.items():
                rules[k] += int(v)
    out["alert_replay"] = rules | {"weeks": len(weeks)}
    save_result(
        13, {k: {str(a): b for a, b in v.items()} if isinstance(v, dict) else v for k, v in out.items()}
    )


if __name__ == "__main__":
    main()
