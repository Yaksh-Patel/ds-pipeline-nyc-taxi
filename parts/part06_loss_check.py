"""Part 6: squared or absolute loss for LightGBM, when the metric is MAE?

Three checks: more trees; the final model's settings on all 300,000 training trips, with an
interval on the difference; and a random hold-out from the training months, where there is
no shift between fitting and scoring.

    OMP_NUM_THREADS=2 python parts/part06_loss_check.py
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from taxi.data import SEED, save_result, splits
from taxi.features import CAT, NUM, ZonePairHistory
from taxi.model import FINAL_PARAMS

full, valid, _ = splits()  # the test month stays closed until Part 9
train = full.sample(100_000, random_state=SEED).sort_values("pickup_at").reset_index(drop=True)
y, y_va = train["duration_min"], valid["duration_min"].to_numpy()
J = {"n_jobs": 2, "random_state": SEED, "verbose": -1}
BASE = dict(learning_rate=0.05, num_leaves=63, **J)


def pipe(**params):
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    cols = ColumnTransformer([("num", "passthrough", NUM), ("cat", codes, CAT)])
    return Pipeline(
        [("history", ZonePairHistory()), ("columns", cols), ("model", lgb.LGBMRegressor(**params))]
    )


# --- 1. April MAE: 500 trees, 1,500 trees, then the final model's settings on every training trip
check, pred = {}, {}
for loss in ("l2", "l1"):
    for trees in (500, 1500):
        k = f"{loss}, {trees} trees, 63 leaves, 100k rows"
        pred[k] = pipe(objective=loss, n_estimators=trees, **BASE).fit(train, y).predict(valid)
        check[k] = mean_absolute_error(y_va, pred[k])
    k = f"{loss}, final params, 300k rows"
    pred[k] = pipe(objective=loss, **J, **FINAL_PARAMS).fit(full, full["duration_min"]).predict(valid)
    check[k] = mean_absolute_error(y_va, pred[k])
print(check)
save_result(6, {"loss_check_valid_mae": check})

# --- 2. how sure is each gap? resample whole April days, pairs kept together
day = valid["pickup_at"].dt.day.to_numpy()
rng = np.random.default_rng(SEED)


def paired_by_day(a, b, draws=5000):
    """MAE of a minus MAE of b. Above zero: b is better."""
    diff = np.abs(y_va - pred[a]) - np.abs(y_va - pred[b])
    g = pd.Series(diff).groupby(day).agg(["sum", "size"]).to_numpy()
    pick = rng.integers(0, len(g), (draws, len(g)))
    boot = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return {
        "diff": diff.mean(),
        "lo": np.percentile(boot, 2.5),
        "hi": np.percentile(boot, 97.5),
        "days_b_wins": int((g[:, 0] > 0).sum()),
        "days": len(g),
    }


detail = {
    "absolute minus squared, by day": {
        s: paired_by_day(f"l1, {s}", f"l2, {s}")
        for s in (
            "500 trees, 63 leaves, 100k rows",
            "1500 trees, 63 leaves, 100k rows",
            "final params, 300k rows",
        )
    }
}
# mean of (prediction - truth), and the share of April trips each model predicts too low
detail["bias"] = {k: float((y_va - p).mean()) for k, p in pred.items()}
detail["share_predicted_low"] = {k: float((p < y_va).mean()) for k, p in pred.items()}

# --- 3. no shift: fit on a random 80% of the 100,000 training trips, score the other 20%
inside = np.random.default_rng(SEED).random(len(train)) < 0.8
a, b = train[inside], train[~inside]
same = {}
for loss in ("l2", "l1"):
    p = pipe(objective=loss, n_estimators=500, **BASE).fit(a, a["duration_min"]).predict(b)
    e = b["duration_min"].to_numpy() - p
    same[loss] = {
        "mae": float(np.abs(e).mean()),
        "bias": float(e.mean()),
        "share_predicted_low": float((e > 0).mean()),
    }
detail["random_holdout_from_training_months"] = same | {"rows": int((~inside).sum())}
print(pd.DataFrame(detail["absolute minus squared, by day"]).T.round(3).to_string())
print({k: v for k, v in detail.items() if k != "absolute minus squared, by day"})
save_result(6, {"loss_check_detail": detail})
