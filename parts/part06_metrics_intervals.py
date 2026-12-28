"""Part 6: metrics side by side, paired differences, error by segment, prediction intervals.

Run part06_models.py first: it leaves its April predictions in artifacts/.

    OMP_NUM_THREADS=2 python parts/part06_metrics_intervals.py
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_gamma_deviance, mean_pinball_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from taxi.data import SEED, load, save_result
from taxi.features import CAT, NUM, ZonePairHistory

saved = pd.read_parquet("artifacts/part06_valid_predictions.parquet")
y = saved["y"].to_numpy()


# --- every metric, written out ------------------------------------------------------------
def metrics(y, p, baseline, n_features=14):
    e, n = y - p, len(y)
    sse, sst = (e**2).sum(), ((y - y.mean()) ** 2).sum()
    r2 = 1 - sse / sst
    p_pos = np.clip(p, 0, None)  # log needs p > -1
    huber = np.where(np.abs(e) <= 5, 0.5 * e**2, 5 * (np.abs(e) - 2.5))
    return {
        "MAE": np.abs(e).mean(),
        "median AE": np.median(np.abs(e)),
        "MSE": (e**2).mean(),
        "RMSE": np.sqrt((e**2).mean()),
        "RMSLE": np.sqrt(((np.log1p(y) - np.log1p(p_pos)) ** 2).mean()),
        "MAPE %": 100 * np.abs(e / y).mean(),
        "sMAPE %": 100 * (2 * np.abs(e) / (np.abs(y) + np.abs(p))).mean(),
        "WAPE %": 100 * np.abs(e).sum() / np.abs(y).sum(),
        "scaled MAE": np.abs(e).mean() / np.abs(y - baseline).mean(),
        "R2": r2,
        "adj R2": 1 - (1 - r2) * (n - 1) / (n - n_features - 1),
        "Huber (5)": huber.mean(),
        "pinball 0.9": np.maximum(0.9 * e, -0.1 * e).mean(),
        "bias": (y - p).mean(),  # actual minus predicted: a plus means too low
    }


route = saved["route median"].to_numpy()
names = ["overall median", "overall mean", "route median", "ridge", "LightGBM, squared", "LightGBM, absolute"]
table = pd.DataFrame({k: metrics(y, saved[k].to_numpy(), route) for k in names})
print(table.round(3).to_string())
R = {"metrics": table.to_dict()}

# deviance: the right yardstick for a positive, skewed target. Undefined if any prediction is <= 0.
models = [k for k in saved.columns if k not in ("y", "pickup_at")]
R["predictions_not_positive"] = {k: int((saved[k] <= 0).sum()) for k in models}
R["gamma_deviance"] = {
    k: float(mean_gamma_deviance(y, saved[k])) for k in models if R["predictions_not_positive"][k] == 0
}
print(R["predictions_not_positive"], R["gamma_deviance"])

# shrink every prediction by a constant: which metric rewards it?
p = saved["LightGBM, squared"].to_numpy()
scales = np.arange(0.60, 1.2001, 0.01)
sweep = pd.DataFrame({round(s, 2): metrics(y, p * s, route) for s in scales}).T
R["best_multiplier"] = {k: float(sweep[k].idxmin()) for k in ("MAE", "RMSE", "MAPE %", "RMSLE", "sMAPE %")}
b = R["best_multiplier"]["MAPE %"]
R["mape_trap"] = {
    "multiplier": b,
    "mape_before": table.loc["MAPE %", "LightGBM, squared"],
    "mape_after": sweep.loc[b, "MAPE %"],
    "bias_before": table.loc["bias", "LightGBM, squared"],
    "bias_after": sweep.loc[b, "bias"],
    "mae_after": sweep.loc[b, "MAE"],
}
R["share_of_mse_from_worst_1pct"] = float(
    np.sort((y - p) ** 2)[-len(y) // 100 :].sum() / ((y - p) ** 2).sum()
)
R["share_of_mae_from_worst_1pct"] = float(
    np.sort(np.abs(y - p))[-len(y) // 100 :].sum() / np.abs(y - p).sum()
)

# --- the one number each metric asks for, on a single route: JFK to Times Square -----------------
q1 = load(["2024-01", "2024-02", "2024-03"])
t = q1.loc[(q1["PULocationID"] == 132) & (q1["DOLocationID"] == 230), "duration_min"].to_numpy()
grid = np.arange(20, 120, 0.1)
E = t[:, None] - grid[None, :]
R["one_route"] = {
    "n": len(t),
    "hist_edges": list(range(20, 155, 5)),
    "hist": np.histogram(t, bins=range(20, 155, 5))[0].tolist(),
    "MAE": float(grid[np.abs(E).mean(0).argmin()]),
    "RMSE": float(grid[(E**2).mean(0).argmin()]),
    "MAPE": float(grid[np.abs(E / t[:, None]).mean(0).argmin()]),
    "pinball 0.9": float(grid[np.maximum(0.9 * E, -0.1 * E).mean(0).argmin()]),
    "median": float(np.median(t)),
    "mean": float(t.mean()),
    "p90": float(np.quantile(t, 0.9)),
}
print(R["one_route"])

# --- is the winner really better? resample whole days, keep the pairs together ------------------
day = saved["pickup_at"].dt.day.to_numpy()
rng = np.random.default_rng(SEED)


def paired_by_day(a, b, draws=5000):
    diff = np.abs(y - saved[a].to_numpy()) - np.abs(y - saved[b].to_numpy())
    g = pd.Series(diff).groupby(day).agg(["sum", "size"]).to_numpy()
    pick = rng.integers(0, len(g), (draws, len(g)))
    boot = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    rows = diff.std() / np.sqrt(len(diff)) * 1.96
    return {
        "diff": diff.mean(),
        "lo": np.percentile(boot, 2.5),
        "hi": np.percentile(boot, 97.5),
        "row_lo": diff.mean() - rows,
        "row_hi": diff.mean() + rows,
        "days_b_wins": int((g[:, 0] > 0).sum()),
        "days": len(g),
    }


R["paired"] = {
    f"{a} minus {b}": paired_by_day(a, b)
    for a, b in [
        ("ridge", "LightGBM, absolute"),
        ("random forest", "LightGBM, absolute"),
        ("LightGBM, squared", "LightGBM, absolute"),
        ("XGBoost, squared", "LightGBM, squared"),
        ("CatBoost, squared", "LightGBM, squared"),
        ("XGBoost, squared", "CatBoost, squared"),
    ]
}
print(pd.DataFrame(R["paired"]).T.round(3).to_string())

# --- where are the errors? ------------------------------------------------------------------------
v = load(["2024-04"])
fit_months = load(["2024-01", "2024-02"])
history = ZonePairHistory().fit(load(["2024-01", "2024-02", "2024-03"]).sample(100_000, random_state=SEED))
v = history.transform(v)
v["p"] = saved["LightGBM, absolute"].to_numpy()
v["err"], v["abs_err"] = y - v["p"], np.abs(v["p"] - y)
v["known_route"] = v.set_index(["PULocationID", "DOLocationID"]).index.isin(history.pair_.index)
v["airport_pickup"] = v["PULocationID"].isin([1, 132, 138])
v["part_of_day"] = pd.cut(v["hour"], [-1, 5, 9, 15, 19, 23], labels=["0-5", "6-9", "10-15", "16-19", "20-23"])
v["predicted"] = pd.cut(v["p"], [0, 10, 20, 30, 45, 200], labels=["<10", "10-20", "20-30", "30-45", "45+"])
seg = {}
for c in ("predicted", "part_of_day", "is_weekend", "airport_pickup", "known_route"):
    g = v.groupby(c, observed=True).agg(
        n=("err", "size"), mae=("abs_err", "mean"), bias=("err", "mean"), mean_y=("duration_min", "mean")
    )
    g["wape"] = 100 * g["mae"] / g["mean_y"]
    g["share_of_error"] = 100 * g["mae"] * g["n"] / v["abs_err"].sum()
    seg[c] = {str(k): r for k, r in g.round(3).to_dict("index").items()}
    print(g.round(2).to_string())
R["segments_lightgbm_absolute"] = seg

# --- prediction intervals: fit on Jan-Feb, calibrate on March, judge on April ----------------------
calib, april = load(["2024-03"]), load(["2024-04"])
tree_cols = ColumnTransformer(
    [
        ("num", "passthrough", NUM),
        (
            "cat",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
            CAT,
        ),
    ]
)


def lgbm(**kw):
    m = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=63, n_jobs=2, random_state=SEED, verbose=-1, **kw
    )
    return Pipeline([("history", ZonePairHistory()), ("columns", tree_cols), ("model", m)]).fit(
        fit_months, fit_months["duration_min"]
    )


ALPHA = 0.10  # 90% intervals
mid = lgbm(objective="l1")
low, high = lgbm(objective="quantile", alpha=ALPHA / 2), lgbm(objective="quantile", alpha=1 - ALPHA / 2)
yc, ya = calib["duration_min"].to_numpy(), april["duration_min"].to_numpy()


def conformal_quantile(scores):
    n = len(scores)
    return np.quantile(scores, np.ceil((n + 1) * (1 - ALPHA)) / n, method="higher")


q_abs = conformal_quantile(np.abs(yc - mid.predict(calib)))
lc, hc = low.predict(calib), high.predict(calib)
q_cqr = conformal_quantile(np.maximum(lc - yc, yc - hc))
m, lo, hi = mid.predict(april), low.predict(april), high.predict(april)
fifth = pd.qcut(m, 5, labels=False)
bands = {
    "split conformal, one width": (m - q_abs, m + q_abs),
    "quantile regression, raw": (lo, hi),
    "conformalised quantile": (lo - q_cqr, hi + q_cqr),
}
R["intervals"] = {
    "q_abs": q_abs,
    "q_cqr": q_cqr,
    "pinball_05": mean_pinball_loss(ya, lo, alpha=0.05),
    "pinball_95": mean_pinball_loss(ya, hi, alpha=0.95),
    "median_pred_by_fifth": [float(np.median(m[fifth == i])) for i in range(5)],
}
for k, (a, b) in bands.items():
    a = np.maximum(a, 0)
    ok = (ya >= a) & (ya <= b)
    R["intervals"][k] = {
        "coverage": ok.mean(),
        "mean_width": (b - a).mean(),
        "above": (ya > b).mean(),
        "below": (ya < a).mean(),
        "coverage_by_fifth": [ok[fifth == i].mean() for i in range(5)],
        "width_by_fifth": [(b - a)[fifth == i].mean() for i in range(5)],
        "lo_by_fifth": [a[fifth == i].mean() for i in range(5)],
        "hi_by_fifth": [b[fifth == i].mean() for i in range(5)],
    }
    print(k, {x: np.round(z, 3) for x, z in R["intervals"][k].items()})
# the same recipe with calibration and test drawn from the same month: the promise holds
perm = rng.permutation(len(ya))
c, t = perm[:50_000], perm[50_000:]
q = conformal_quantile(np.maximum(lo[c] - ya[c], ya[c] - hi[c]))
R["intervals"]["cqr_same_month"] = float(((ya[t] >= lo[t] - q) & (ya[t] <= hi[t] + q)).mean())
R["intervals"]["cqr_on_calibration_month_q"] = float(q)
print(R["intervals"]["cqr_same_month"], q_abs, q_cqr)
save_result(6, {"metrics_and_intervals": R})
