"""Part 4, splitting and leakage: what a random split and a column from the future do to a score."""

import lightgbm as lgb
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import train_test_split

from taxi.data import SEED, save_result, splits
from taxi.features import CAT, NUM, ZonePairHistory
from taxi.model import make_pipeline

tr, va, te = splits()
y = "duration_min"
r = {}

# 1. same model, same number of training rows, scored on two kinds of unseen data
fit, held = train_test_split(tr, test_size=0.2, random_state=SEED)
m = make_pipeline().set_params(model__n_jobs=2).fit(fit, fit[y])
r["random_vs_time"] = {
    "random_20pct_of_jan_mar": mae(held[y], m.predict(held)),
    "april": mae(va[y], m.predict(va)),
    "may": mae(te[y], m.predict(te)),
}
r["median_duration"] = {"random_holdout": held[y].median(), "april": va[y].median(), "may": te[y].median()}

# 2. add columns that do not exist yet when the passenger gets in
hist = ZonePairHistory().fit(tr)
A, B = hist.transform(tr), hist.transform(va)


def score(extra):
    cols = NUM + CAT + extra
    X, Z = A[cols].copy(), B[cols].copy()
    for c in CAT:
        cats = sorted(X[c].dropna().unique())
        X[c], Z[c] = (f[c].astype("category").cat.set_categories(cats) for f in (X, Z))
    g = lgb.LGBMRegressor(objective="l1", random_state=SEED, n_jobs=2, verbose=-1).fit(X, A[y])
    return mae(B[y], g.predict(Z)), dict(zip(cols, g.booster_.feature_importance("gain")))


honest, _ = score([])
r["leak"] = {"honest": honest}
for name, extra in {
    "plus_distance": ["trip_distance"],
    "plus_fare": ["fare_amount"],
    "plus_both": ["trip_distance", "fare_amount"],
    "plus_tip": ["tip_amount"],
}.items():
    s, gain = score(extra)
    r["leak"][name] = s
    r["leak"][name + "_gain_share"] = float(sum(gain[c] for c in extra) / sum(gain.values()))

save_result(4, {"leakage": r})
print(r)
