"""Part 7: how the way you split changes the score, and whether two models really differ."""

import numpy as np
from part07_bakeoff import MODELS, lgbm
from part07_common import labelled, tree_columns
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

from taxi.data import SEED, save_result
from taxi.features import ZonePairHistory, is_late

tr, va, _ = labelled()
raw = tr.drop(
    columns=["pair_median_min", "pair_median_miles", "pu_median_min", "do_median_min", "late", "route_known"]
)


def fold_auc(a, b):
    """Refit the route history AND the label inside the fold, then the model."""
    h = ZonePairHistory().fit(raw.iloc[a])
    out = []
    for i in (a, b):
        d = h.transform(raw.iloc[i])
        key = d.set_index(["PULocationID", "DOLocationID"]).index
        d["route_known"] = key.isin(h.pair_.index).astype(int)
        out.append((d, is_late(d)))
    (A, ya), (B, yb) = out
    m = make_pipeline(tree_columns(), lgbm()).fit(A, ya)
    return roc_auc_score(yb, m.predict_proba(B)[:, 1]), yb.mean()


day = raw["pickup_at"].dt.date.astype(str).to_numpy()
week = ((raw["pickup_at"] - raw["pickup_at"].min()).dt.days // 7).to_numpy()
y = tr["late"].to_numpy()
schemes = {
    "random_stratified": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw, y)),
    "grouped_by_day": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, y, day)),
    "forward_in_time": [
        (np.flatnonzero(week < w), np.flatnonzero((week >= w) & (week < w + 1))) for w in (8, 9, 10, 11, 12)
    ],
}
R = {}
for name, folds in schemes.items():
    r = [fold_auc(a, b) for a, b in folds]
    R[name] = {"auc": [x[0] for x in r], "mean": np.mean([x[0] for x in r]), "sd": np.std([x[0] for x in r], ddof=1),
               "late_rate": [x[1] for x in r]}  # fmt: skip
    print(name, R[name], flush=True)

# why the train rate is low: each training trip is judged against a median it helped to set
R["train_late_rate"] = {
    "own_history": tr["late"].mean(), "held_out_history": np.mean(R["random_stratified"]["late_rate"]),
    "by_month": tr.groupby("month")["late"].mean().to_dict(),
}  # fmt: skip
print(R["train_late_rate"])

# is one model better than another? resample whole days of April, not trips -------------------------
P = {}
for name in ("lightgbm", "xgboost", "logistic_shaped"):
    data, columns, model = MODELS[name]
    P[name] = make_pipeline(columns, model).fit(data, data["late"]).predict_proba(va)[:, 1]
yv, d = va["late"].to_numpy(), va["pickup_at"].dt.day.to_numpy()
rows = {k: np.flatnonzero(d == k) for k in np.unique(d)}
rng = np.random.default_rng(SEED)
for other in ("xgboost", "logistic_shaped"):
    diffs = []
    for _ in range(300):
        i = np.concatenate([rows[k] for k in rng.choice(list(rows), len(rows))])
        diffs.append(roc_auc_score(yv[i], P["lightgbm"][i]) - roc_auc_score(yv[i], P[other][i]))
    R[f"lightgbm_minus_{other}"] = {
        "diff": roc_auc_score(yv, P["lightgbm"]) - roc_auc_score(yv, P[other]),
        "lo": np.quantile(diffs, 0.025), "hi": np.quantile(diffs, 0.975),
    }  # fmt: skip
    print(other, R[f"lightgbm_minus_{other}"])
save_result(7, {"cv": R})
