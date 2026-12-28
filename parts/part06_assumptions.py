"""Part 6: linear regression assumptions, one by one, on a real explanatory model.

Route history is learned on Jan-Feb 2024; the regression is fitted on 20,000 March trips,
so no trip helped to compute its own "usual" distance.

    OMP_NUM_THREADS=2 python parts/part06_assumptions.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import mean_absolute_error
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from taxi.data import load, save_result
from taxi.features import ZonePairHistory

R: dict = {}


def add_columns(d):
    d = history.transform(d)
    d["miles"] = d["pair_median_miles"]
    d["busy"] = ((d["dow"] < 5) & d["hour"].between(7, 18)).astype(int)
    d["pax"] = d["passenger_count"].fillna(1)
    d["zone"] = d["PULocationID"]
    d["clock_hour"] = d["pickup_at"].dt.floor("h")
    pair = d.set_index(["PULocationID", "DOLocationID"]).index
    d["known_route"] = pair.isin(history.pair_.index).astype(int)
    return d


history = ZonePairHistory().fit(load(["2024-01", "2024-02"]))
march = add_columns(load(["2024-03"]))
april = add_columns(load(["2024-04"]))
d = march.sample(20_000, random_state=42).sort_values("pickup_at").reset_index(drop=True)

# --- the model -------------------------------------------------------------------------
FORMULA = "duration_min ~ miles + busy + is_night + is_weekend + pax"
ols = smf.ols(FORMULA, d).fit()
print(ols.summary().tables[1])
R["ols"] = {
    "n": len(d),
    "r2": ols.rsquared,
    "coef": ols.params.to_dict(),
    "se": ols.bse.to_dict(),
    "ci": {k: v for k, v in zip(ols.params.index, ols.conf_int().values.tolist())},
    "p": ols.pvalues.to_dict(),
    "resid_sd": float(np.sqrt(ols.scale)),
}

# --- 1 linearity ------------------------------------------------------------------------
band = pd.qcut(d["miles"], 10)
curve = (
    d.assign(resid=ols.resid)
    .groupby(band, observed=True)
    .agg(miles=("miles", "mean"), mean=("resid", "mean"), sd=("resid", "std"), n=("resid", "size"))
)
print(curve.round(2))
R["resid_by_miles_decile"] = curve.reset_index(drop=True).round(4).to_dict("list")
reset = linear_reset(ols, power=2, use_f=True)
SPLINE = FORMULA.replace("miles +", "cr(miles, df=5, constraints='center') +")
spline = smf.ols(SPLINE, d).fit()
curve_s = d.assign(resid=spline.resid).groupby(band, observed=True)["resid"].mean()
R["linearity"] = {
    "reset_F": float(reset.fvalue),
    "reset_p": float(reset.pvalue),
    "r2_line": ols.rsquared,
    "r2_spline": spline.rsquared,
    "worst_decile_line": float(curve["mean"].abs().max()),
    "worst_decile_spline": float(curve_s.abs().max()),
    "spline_deciles": curve_s.round(3).tolist(),
    "mae_april_line": mean_absolute_error(april["duration_min"], ols.predict(april)),
    "mae_april_spline": mean_absolute_error(april["duration_min"], spline.predict(april)),
}

# --- 2 independence -----------------------------------------------------------------------
dw = durbin_watson(ols.resid)  # rows are in pickup order
se = pd.DataFrame({"classical": ols.bse, "HC3": ols.get_robustcov_results("HC3").bse})
for name, col in (("by_hour", "clock_hour"), ("by_zone", "zone")):
    codes = pd.factorize(d[col])[0]
    se[name] = smf.ols(FORMULA, d).fit(cov_type="cluster", cov_kwds={"groups": codes}).bse
    R[f"n_clusters_{name}"] = int(codes.max() + 1)
print("Durbin-Watson", round(dw, 2))
print(se.round(3))
R["durbin_watson"] = dw
R["se"] = se.to_dict()


# --- 3 constant variance ------------------------------------------------------------------
X = ols.model.exog
bp, wh = het_breuschpagan(ols.resid, X), het_white(ols.resid, X)
rng = np.random.default_rng(42)
small = []
for _ in range(200):
    s = march.iloc[rng.choice(len(march), 100, replace=False)]
    f = smf.ols(FORMULA, s).fit()
    small.append(het_breuschpagan(f.resid, f.model.exog)[1])
var_model = smf.ols("np.log(r2) ~ np.log(miles)", d.assign(r2=ols.resid**2)).fit()
wls = smf.wls(FORMULA, d, weights=1 / np.exp(var_model.fittedvalues)).fit()
R["variance"] = {
    "bp_lm": bp[0],
    "bp_p": bp[1],
    "white_lm": wh[0],
    "white_p": wh[1],
    "bp_reject_share_n100": float(np.mean(np.array(small) < 0.05)),
    "wls_miles": wls.params["miles"],
    "wls_miles_se": wls.bse["miles"],
}
lo, hi = np.percentile(ols.fittedvalues, [20, 80])
R["variance"]["sd_shortest_fifth"] = float(ols.resid[ols.fittedvalues <= lo].std())
R["variance"]["sd_longest_fifth"] = float(ols.resid[ols.fittedvalues >= hi].std())

# --- 4 normal errors ----------------------------------------------------------------------
jb = jarque_bera(ols.resid)
log_ols = smf.ols(FORMULA.replace("duration_min", "np.log(duration_min)"), d).fit()
jb_log = jarque_bera(log_ols.resid)
q = np.array([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
R["normality"] = {
    "jb": jb[0],
    "skew": jb[2],
    "kurtosis": jb[3],
    "log_skew": jb_log[2],
    "log_kurtosis": jb_log[3],
    "qq_q": q.tolist(),
    "qq_z": stats.norm.ppf(q).tolist(),
    "qq_resid_sd": (np.quantile(ols.resid, q) / ols.resid.std()).tolist(),
}
# does the 95% interval for the miles coefficient still work? repeat the study many times
truth = smf.ols(FORMULA, march).fit().params["miles"]
Xall = sm.add_constant(march[["miles", "busy", "is_night", "is_weekend", "pax"]]).to_numpy(float)
yall = march["duration_min"].to_numpy()
cover = {}
for n in (50, 200, 2000):
    hit = {"nonrobust": [], "HC3": []}
    for _ in range(1000):
        i = rng.choice(len(yall), n, replace=False)
        fit = sm.OLS(yall[i], Xall[i]).fit()
        for kind, inside in hit.items():
            b, s = fit.params[1], (fit.bse[1] if kind == "nonrobust" else fit.HC3_se[1])
            t = stats.t.ppf(0.975, n - Xall.shape[1])
            inside.append(abs(b - truth) <= t * s)
    cover[n] = {k: float(np.mean(v)) for k, v in hit.items()}
print("coverage of the 95% interval for miles", cover)
R["coef_interval_coverage"] = cover
# ... and the 95% interval for a single new trip?
pi = ols.get_prediction(april).summary_frame(alpha=0.05)
inside = april["duration_min"].between(pi["obs_ci_lower"], pi["obs_ci_upper"])
fifth = pd.qcut(ols.predict(april), 5, labels=False, duplicates="drop")
R["ols_prediction_interval"] = {
    "overall": float(inside.mean()),
    "shortest_fifth": float(inside[fifth == fifth.min()].mean()),
    "longest_fifth": float(inside[fifth == fifth.max()].mean()),
    "share_negative_lower": float((pi["obs_ci_lower"] < 0).mean()),
    "misses_above": float((april["duration_min"] > pi["obs_ci_upper"]).mean()),
    "misses_below": float((april["duration_min"] < pi["obs_ci_lower"]).mean()),
}


# --- 5 multicollinearity --------------------------------------------------------------------
def vif_table(data, cols):
    M = sm.add_constant(data[cols]).to_numpy(float)
    return {c: float(variance_inflation_factor(M, i + 1)) for i, c in enumerate(cols)}


def condition_number(data, cols):
    Z = (data[cols] - data[cols].mean()) / data[cols].std()
    return float(np.linalg.cond(Z.to_numpy(float)))


BASE = ["miles", "busy", "is_night", "is_weekend", "pax"]
WIDE = ["miles", "pair_median_min", "pu_median_min", "do_median_min"] + BASE[1:]
d["usual_mph"] = 60 * d["miles"] / d["pair_median_min"]
april["usual_mph"] = 60 * april["miles"] / april["pair_median_min"]
COMBINED = ["pair_median_min", "usual_mph", "pu_median_min", "do_median_min"] + BASE[1:]
R["collinearity"] = {"corr_miles_minutes": float(d["miles"].corr(d["pair_median_min"]))}
for name, cols in {
    "base": BASE,
    "wide": WIDE,
    "drop_miles": WIDE[1:],
    "combined": COMBINED,
    "with_km": WIDE + ["km_rounded"],
}.items():
    d["km_rounded"] = (d["miles"] * 1.609344).round(0)
    april["km_rounded"] = (april["miles"] * 1.609344).round(0)
    f = smf.ols("duration_min ~ " + " + ".join(cols), d).fit()
    R["collinearity"][name] = {
        "vif": vif_table(d, cols),
        "cond": condition_number(d, cols),
        "coef": f.params.to_dict(),
        "se": f.bse.to_dict(),
        "r2": f.rsquared,
        "mae_april": mean_absolute_error(april["duration_min"], f.predict(april)),
    }
    print(
        name, {k: round(v, 2) for k, v in vif_table(d, cols).items()}, round(f.params.get("miles", np.nan), 3)
    )
# the same two coefficients re-estimated on 300 small samples: the cloud in the sketch
boot = []
for _ in range(300):
    s = march.iloc[rng.choice(len(march), 1000, replace=False)]
    M = sm.add_constant(s[["miles", "pair_median_min"]]).to_numpy(float)
    a = np.linalg.lstsq(M, s["duration_min"].to_numpy(), rcond=None)[0]
    boot.append([a[1], a[2]])
boot = np.array(boot)
R["cloud"] = {
    "points": boot.round(4).tolist(),
    "corr": float(np.corrcoef(boot.T)[0, 1]),
    "sd_miles": float(boot[:, 0].std()),
    "sd_minutes": float(boot[:, 1].std()),
    "share_miles_negative": float((boot[:, 0] < 0).mean()),
    # what the pair adds for a typical 3-mile, 14-minute route: stable, unlike its two parts
    "sum_3mi_14min_sd": float((3 * boot[:, 0] + 14 * boot[:, 1]).std()),
    "sum_3mi_14min_mean": float((3 * boot[:, 0] + 14 * boot[:, 1]).mean()),
    "part_3mi_sd": float((3 * boot[:, 0]).std()),
    "part_14min_sd": float((14 * boot[:, 1]).std()),
}

# --- 6 exogeneity -----------------------------------------------------------------------------
for t in (d, march):
    t["airport"] = t["PULocationID"].isin([1, 132, 138]).astype(int)  # Newark, JFK, LaGuardia
alone = smf.ols("duration_min ~ airport", d).fit()
with_miles = smf.ols("duration_min ~ airport + miles", d).fit()
R["omitted"] = {
    "airport_alone": alone.params["airport"],
    "airport_alone_ci": alone.conf_int().loc["airport"].tolist(),
    "airport_with_miles": with_miles.params["airport"],
    "airport_with_miles_ci": with_miles.conf_int().loc["airport"].tolist(),
    "mean_miles_airport": float(d.loc[d.airport == 1, "miles"].mean()),
    "mean_miles_other": float(d.loc[d.airport == 0, "miles"].mean()),
    "corr_resid_miles_when_omitted": float(np.corrcoef(alone.resid, d["miles"])[0, 1]),
    "corr_resid_miles_when_included": float(np.corrcoef(with_miles.resid, d["miles"])[0, 1]),
}

# --- 7 influential points ------------------------------------------------------------------------
infl = ols.get_influence()
d["cook"], d["leverage"], d["fitted"] = infl.cooks_distance[0], infl.hat_matrix_diag, ols.fittedvalues
top = d.nlargest(200, "cook")
R["influence"] = {
    "threshold": 4 / len(d),
    "share_over_threshold": float((d["cook"] > 4 / len(d)).mean()),
    "max_cook": float(d["cook"].max()),
    "max_leverage": float(d["leverage"].max()),
    "mean_leverage": float(d["leverage"].mean()),
    "miles_coef_without_flagged": smf.ols(FORMULA, d[d["cook"] <= 4 / len(d)]).fit().params["miles"],
    "miles_coef_without_top200": smf.ols(FORMULA, d.drop(top.index)).fit().params["miles"],
    "miles_coef_huber": smf.rlm(FORMULA, d, M=sm.robust.norms.HuberT()).fit().params["miles"],
    "unknown_route_share_all": float(1 - d["known_route"].mean()),
    "unknown_route_share_top200": float(1 - top["known_route"].mean()),
    "unknown_route_mean_resid": float(ols.resid[d["known_route"] == 0].mean()),
}
mid_band = d["miles"].between(1.41, 1.7, inclusive="right")
known = d["known_route"] == 1
R["influence"] |= {
    "band5_unknown_share": float((~known)[mid_band].mean()),
    "band5_sd_all": float(ols.resid[mid_band].std()),
    "band5_sd_known": float(ols.resid[mid_band & known].std()),
}
cols = [
    "pu_zone",
    "do_borough",
    "miles",
    "trip_distance",
    "duration_min",
    "fitted",
    "cook",
    "leverage",
    "known_route",
]
print(d.nlargest(12, "cook")[cols].round(4).to_string())
R["influence"]["top"] = d.nlargest(12, "cook")[cols].round(5).to_dict("records")

# --- after the repairs ------------------------------------------------------------------------------
FIXED = "np.log(duration_min) ~ cr(np.log(miles), df=5, constraints='center') + known_route + busy + is_night + is_weekend + pax"
for name, data in (("fixed", d),):
    codes = pd.factorize(data["zone"])[0]
    fx = smf.ols(FIXED, data).fit(cov_type="cluster", cov_kwds={"groups": codes})
    flo, fhi = np.percentile(fx.fittedvalues, [20, 80])
    R[name] = {
        "n": len(data),
        "skew": float(stats.skew(fx.resid)),
        "kurtosis": float(stats.kurtosis(fx.resid, fisher=False)),
        "sd_shortest_fifth": float(fx.resid[fx.fittedvalues <= flo].std()),
        "sd_longest_fifth": float(fx.resid[fx.fittedvalues >= fhi].std()),
        "coef": fx.params.to_dict(),
        "se": fx.bse.to_dict(),
        "p": fx.pvalues.to_dict(),
        "pct": {k: float(100 * (np.exp(fx.params[k]) - 1)) for k in BASE[1:]},
        "pct_ci": {k: (100 * (np.exp(fx.conf_int().loc[k]) - 1)).tolist() for k in BASE[1:]},
    }
    # retransformation: exp(mean of log) is not the mean
    raw = np.exp(fx.predict(april))
    smear = float(np.exp(fx.resid).mean())
    y = april["duration_min"]
    R[name] |= {
        "smearing": smear,
        "april_mean_actual": float(y.mean()),
        "april_mean_naive": float(raw.mean()),
        "april_mean_smeared": float((raw * smear).mean()),
        "april_mae_naive": mean_absolute_error(y, raw),
        "april_mae_smeared": mean_absolute_error(y, raw * smear),
        "april_rmse_naive": float(np.sqrt(((y - raw) ** 2).mean())),
        "april_rmse_smeared": float(np.sqrt(((y - raw * smear) ** 2).mean())),
        "april_mae_ols_raw": mean_absolute_error(y, ols.predict(april)),
    }

save_result(6, {"assumptions": R})
