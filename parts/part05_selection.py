"""Part 5, second half: which selection methods let planted noise through?

Run parts/part05_features.py first; it writes the feature tables this reads.

The post quotes validation (April) numbers only. The test (May) column of the elbow is saved
for the record: nothing was chosen on it.
"""

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import (
    RFECV,
    SelectKBest,
    SequentialFeatureSelector,
    f_classif,
    f_regression,
    mutual_info_regression,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LassoCV, LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from taxi.data import ROOT, SEED, save_result
from taxi.features import CAT, NUM, is_late

warnings.filterwarnings("ignore", message="X does not have valid feature names")
Y = "duration_min"
CACHE = ROOT / "artifacts/part05"
tr, va, te = (pd.read_parquet(CACHE / f"{n}.parquet") for n in ("train", "valid", "test"))
R: dict = {}

GEO = ["geo_miles", "geo_bearing", "pu_x", "pu_y", "do_x", "do_y"]
REAL = NUM + CAT + GEO + ["pace_last_hour", "month"]
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(tr[CAT])
MED = tr[[c for c in REAL if c not in CAT]].median()


def table(d, seed):
    """All candidates as numbers, plus ten columns that cannot possibly help."""
    rng = np.random.default_rng(seed)
    X = d[REAL].copy()
    X[CAT] = enc.transform(d[CAT])
    X = X.fillna(MED).astype(float)
    n = len(X)
    for i in (1, 2, 3):
        X[f"noise_normal_{i}"] = rng.normal(size=n)
    for i in (1, 2):
        X[f"noise_uniform_{i}"] = rng.uniform(size=n)
        X[f"noise_5_levels_{i}"] = rng.integers(0, 5, n)
    for c in ("PULocationID", "hour", "pair_median_min"):
        X[f"noise_shuffled_{c}"] = rng.permutation(X[c].to_numpy())
    return X.reset_index(drop=True), d[Y].reset_index(drop=True)


Xtr, ytr = table(tr, 1)
Xva, yva = table(va, 2)
Xte, yte = table(te, 3)
ALL = list(Xtr.columns)
NOISE = [c for c in ALL if c.startswith("noise_")]
R["candidates"] = {"real": len(REAL), "noise": len(NOISE)}


def booster(seed=SEED, **kw):
    return lgb.LGBMRegressor(**{"objective": "l1", "random_state": seed, "n_jobs": 2, "verbose": -1} | kw)


def boruta(X, y, rounds=20):
    """Boruta's idea in a few lines: beat the best shuffled copy, more often than luck allows."""
    rng, hits = np.random.default_rng(SEED), np.zeros(X.shape[1])
    for r in range(rounds):
        shadow = np.column_stack([rng.permutation(X[c].to_numpy()) for c in X])
        f = RandomForestRegressor(100, max_depth=7, max_features="sqrt", n_jobs=2, random_state=r)
        imp = f.fit(np.hstack([X.to_numpy(), shadow]), y).feature_importances_
        hits += imp[: X.shape[1]] > imp[X.shape[1] :].max()
    p = np.array([binomtest(int(h), rounds, 0.5, alternative="greater").pvalue for h in hits])
    return hits, p < 0.05 / X.shape[1]  # Bonferroni across features


# ---------------------------------------------------------------- 1. every method, same rows
def compare(n, draw=SEED, forward=False):
    ix = np.random.default_rng(draw).choice(len(Xtr), n, replace=False)
    X, y = Xtr.iloc[ix].reset_index(drop=True), ytr.iloc[ix].reset_index(drop=True)
    Xs = pd.DataFrame(StandardScaler().fit_transform(X), columns=ALL)
    vix = np.random.default_rng(SEED).choice(len(Xva), 10_000, replace=False)
    Xv, yv = Xva.iloc[vix], yva.iloc[vix]
    score, keep, secs = {}, {}, {}

    def record(name, s, k, t):
        score[name] = None if s is None else pd.Series(np.asarray(s, float), ALL)
        keep[name] = [c for c, on in zip(ALL, np.asarray(k)) if on]
        secs[name] = time.time() - t

    t = time.time()
    F, p = f_regression(X, y)
    record("F-test, p < 0.05", F, p < 0.05, t)
    t = time.time()
    mi = mutual_info_regression(X, y, random_state=SEED, n_jobs=2)
    record("mutual information > 0", mi, mi > 0, t)
    t = time.time()
    la = LassoCV(cv=5, random_state=SEED, n_jobs=2).fit(Xs, y)
    record("lasso, non-zero weight", np.abs(la.coef_), la.coef_ != 0, t)
    t = time.time()
    m = booster().fit(X, y)
    record(
        "LightGBM split count > 0",
        m.booster_.feature_importance("split"),
        m.booster_.feature_importance("split") > 0,
        t,
    )
    record(
        "LightGBM gain > 0",
        m.booster_.feature_importance("gain"),
        m.booster_.feature_importance("gain") > 0,
        t,
    )
    t = time.time()
    s = np.abs(shap.TreeExplainer(m).shap_values(Xv.iloc[:3000])).mean(0)
    record("mean |SHAP| > 0", s, s > 0, t)
    t = time.time()
    pi = permutation_importance(m, Xv, yv, scoring="neg_mean_absolute_error", n_repeats=5, random_state=SEED)
    record("permutation, mean > 2 sd", pi.importances_mean, pi.importances_mean > 2 * pi.importances_std, t)
    t = time.time()
    rf = RFECV(
        booster(n_estimators=60, importance_type="gain"), step=2, cv=3, scoring="neg_mean_absolute_error"
    ).fit(X, y)
    record("RFECV on gain", None, rf.support_, t)
    t = time.time()
    hits, ok = boruta(X, y)
    record("Boruta", hits, ok, t)
    if forward:
        t = time.time()
        sf = SequentialFeatureSelector(
            booster(n_estimators=60),
            direction="forward",
            tol=0.01,
            cv=3,
            n_features_to_select="auto",
            scoring="neg_mean_absolute_error",
        ).fit(X, y)
        record("forward, stop at +0.01", None, sf.get_support(), t)
    keep["all 32 candidates"], keep["the 22 real ones"] = ALL, REAL
    out = {}
    for name, cols in keep.items():
        sc = score.get(name)
        out[name] = {
            "kept": len(cols),
            "noise_kept": sum(c in NOISE for c in cols),
            "real_below_best_noise": None if sc is None else int((sc[REAL] <= sc[NOISE].max()).sum()),
            "valid_mae": float(
                np.mean(
                    [
                        mean_absolute_error(
                            yva, booster(sd, colsample_bytree=0.8).fit(X[cols], y).predict(Xva[cols])
                        )
                        for sd in (0, 1, 2)
                    ]
                )
            ),
            "seconds": secs.get(name),
            "real_dropped": [c for c in REAL if c not in cols],
        }
        print(n, draw, name, {k: v for k, v in out[name].items()}, flush=True)
    return out


runs = [compare(2_000, draw, forward=draw == 0) for draw in range(5)]
R["methods_2000_rows_5_draws"] = {
    name: {
        k: None if runs[0][name][k] is None else float(np.mean([r[name][k] for r in runs if name in r]))
        for k in ("kept", "noise_kept", "real_below_best_noise", "valid_mae", "seconds")
    }
    | {
        "noise_kept_each_draw": [r[name]["noise_kept"] for r in runs if name in r],
        "valid_mae_each_draw": [round(r[name]["valid_mae"], 3) for r in runs if name in r],
    }
    for name in runs[0]
}
R["methods_30000_rows"] = compare(30_000)

# ---------------------------------------------------------------- 2. the elbow
# Rank inside the training months (fit Jan-Feb, permute on March), score on April. May is saved, not used.
early = np.flatnonzero((tr["month_id"] != "2024-03").to_numpy())
march = np.flatnonzero((tr["month_id"] == "2024-03").to_numpy())
rng = np.random.default_rng(SEED)
a, b = rng.choice(early, 40_000, replace=False), rng.choice(march, 10_000, replace=False)
left, dropped = ALL.copy(), []
while len(left) > 1:
    m = booster().fit(Xtr.iloc[a][left], ytr.iloc[a])
    pi = permutation_importance(
        m, Xtr.iloc[b][left], ytr.iloc[b], scoring="neg_mean_absolute_error", n_repeats=2, random_state=SEED
    )
    worst = left[int(np.argmin(pi.importances_mean))]
    left.remove(worst)
    dropped.append(worst)
order = left + dropped[::-1]  # best first
R["elbow"] = {"order": order, "rows": 60_000, "seeds": 3, "valid": {}, "valid_sd": {}, "test": {}}
c = rng.choice(len(Xtr), 60_000, replace=False)
for k in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 22, 27, 32]:
    fits = [booster(sd, colsample_bytree=0.8).fit(Xtr.iloc[c][order[:k]], ytr.iloc[c]) for sd in range(3)]
    v = [mean_absolute_error(yva, m.predict(Xva[order[:k]])) for m in fits]
    R["elbow"]["valid"][k], R["elbow"]["valid_sd"][k] = float(np.mean(v)), float(np.std(v))
    R["elbow"]["test"][k] = float(
        np.mean([mean_absolute_error(yte, m.predict(Xte[order[:k]])) for m in fits])
    )
print(R["elbow"], flush=True)

# ---------------------------------------------------------------- 3. importance when features overlap
DIST = ["pair_median_min", "pair_median_miles", "geo_miles"]
cols = [x for x in REAL if x not in DIST]


def shuffle_cost(m, X, y, group):
    base, out = mean_absolute_error(y, m.predict(X)), []
    for r in range(5):
        Z, ix = X.copy(), np.random.default_rng(r).permutation(len(X))
        Z[group] = X[group].to_numpy()[ix]  # move the whole group together
        out.append(mean_absolute_error(y, m.predict(Z)) - base)
    return float(np.mean(out))


Xv, yv = Xva.iloc[:20_000], yva.iloc[:20_000]
one = booster().fit(Xtr.iloc[c][cols + ["pair_median_min"]], ytr.iloc[c])
three = booster().fit(Xtr.iloc[c][cols + DIST], ytr.iloc[c])
R["overlap"] = {
    "spearman": Xtr[DIST].corr(method="spearman").round(3).to_dict(),
    "pair_median_min alone in the model": shuffle_cost(
        one, Xv[cols + ["pair_median_min"]], yv, ["pair_median_min"]
    ),
    "with its two relatives": {x: shuffle_cost(three, Xv[cols + DIST], yv, [x]) for x in DIST},
    "all three shuffled together": shuffle_cost(three, Xv[cols + DIST], yv, DIST),
    "valid_mae_one": mean_absolute_error(yva, one.predict(Xva[cols + ["pair_median_min"]])),
    "valid_mae_three": mean_absolute_error(yva, three.predict(Xva[cols + DIST])),
}

# ---------------------------------------------------------------- 4. stability selection
ix = np.random.default_rng(SEED).choice(len(Xtr), 2_000, replace=False)
Xs = pd.DataFrame(StandardScaler().fit_transform(Xtr.iloc[ix]), columns=ALL)
ys, freq = ytr.iloc[ix].to_numpy(), np.zeros(len(ALL))
alpha = LassoCV(cv=5, random_state=SEED).fit(Xs, ys).alpha_
rng = np.random.default_rng(SEED)
for _ in range(100):
    half = rng.choice(2_000, 1_000, replace=False)
    freq += Lasso(alpha).fit(Xs.iloc[half], ys[half]).coef_ != 0
freq = pd.Series(freq / 100, ALL).sort_values(ascending=False)
R["stability"] = {
    "alpha": float(alpha),
    "frequency": freq.to_dict(),
    "kept_at_0.8": freq[freq >= 0.8].index.tolist(),
    "max_noise": float(freq[NOISE].max()),
}

# ---------------------------------------------------------------- 5. selecting outside cross-validation
cv, clf = StratifiedKFold(5, shuffle=True, random_state=0), LogisticRegression(max_iter=1000)
t, outside, inside = np.repeat([0, 1], 100), [], []
for seed in range(20):
    A = np.random.default_rng(seed).normal(size=(200, 5_000))  # pure noise: the honest AUC is 0.5
    picked = SelectKBest(f_classif, k=20).fit_transform(A, t)  # WRONG: has seen every label
    outside.append(cross_val_score(clf, picked, t, cv=cv, scoring="roc_auc").mean())
    pipe = make_pipeline(SelectKBest(f_classif, k=20), clf)  # selection refitted in every fold
    inside.append(cross_val_score(pipe, A, t, cv=cv, scoring="roc_auc").mean())
R["selection_outside_cv_auc"], R["selection_inside_cv_auc"] = float(np.mean(outside)), float(np.mean(inside))


# ---------------------------------------------------------------- 6. information value
def woe_iv(x, late, bins=10):
    """Weight of evidence per bin, and their weighted sum. 0.5 keeps empty cells finite."""
    b = pd.qcut(x, bins, duplicates="drop") if bins else x
    n = pd.crosstab(b, late) + 0.5
    good, bad = n[0] / n[0].sum(), n[1] / n[1].sum()
    woe = np.log(good / bad)
    return woe, float(((good - bad) * woe).sum())


late = is_late(tr).to_numpy()
R["late_rate"] = {"train": float(late.mean()), "valid": float(is_late(va).mean())}
R["iv_10_bins_all_rows"] = {
    x: woe_iv(Xtr[x], late)[1]
    for x in (
        "pace_last_hour",
        "hour",
        "pair_median_min",
        "geo_miles",
        "dow",
        "passenger_count",
        "noise_normal_1",
    )
}
R["iv_woe_hour"] = {str(k): float(v) for k, v in woe_iv(Xtr["hour"], late, None)[0].items()}
R["iv_shuffled_zone"] = {}
for n in (2_000, 5_000, 20_000, 300_000):
    j = np.random.default_rng(SEED).choice(len(Xtr), n, replace=False)
    z = Xtr["noise_shuffled_PULocationID"].iloc[j].to_numpy()
    w, iv = woe_iv(pd.Series(z), late[j], None)
    R["iv_shuffled_zone"][n] = {"levels": len(w), "late_rows": int(late[j].sum()), "iv": iv}
# what that "strong" IV is worth: score the April rows with the WOE learned on 5,000 noise rows
j = np.random.default_rng(SEED).choice(len(Xtr), 5_000, replace=False)
w, _ = woe_iv(pd.Series(Xtr["noise_shuffled_PULocationID"].iloc[j].to_numpy()), late[j], None)
R["iv_shuffled_zone_auc"] = {
    "same_5000_rows": roc_auc_score(late[j], -Xtr["noise_shuffled_PULocationID"].iloc[j].map(w)),
    "validation": roc_auc_score(is_late(va), -Xva["noise_shuffled_PULocationID"].map(w).fillna(0)),
}

if __name__ == "__main__":
    import json

    save_result(5, {"selection": R})
    print(json.dumps({k: v for k, v in R.items() if not k.startswith("methods")}, indent=1, default=float))
