"""Part 7: the assumptions of logistic regression, one at a time, in statsmodels."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from part07_common import labelled
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import SplineTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor

from taxi.data import SEED, save_result

warnings.filterwarnings("ignore", category=RuntimeWarning)
tr, va, _ = labelled()
R = {}


def design(d):
    """Small, readable model: every feature enters as one straight line."""
    return sm.add_constant(
        pd.DataFrame(
            {
                "usual_min_10": d["pair_median_min"] / 10,  # per 10 minutes
                "usual_miles": d["pair_median_miles"],
                "hour": d["hour"],
                "weekend": d["is_weekend"],
                "night": d["is_night"],
                "new_route": 1 - d["route_known"],
            }
        ).astype(float)
    )


def vif(X):
    return {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"}


X, y = design(tr), tr["late"]
fit = sm.Logit(y, X).fit(disp=0)
R["naive_coef"] = fit.params.to_dict()
R["naive_valid"] = {
    "auc": roc_auc_score(va["late"], fit.predict(design(va))),
    "log_loss": log_loss(va["late"], fit.predict(design(va))),
}


# 1. linearity in the log-odds: empirical logits by bin, then Box-Tidwell -----------------------
def empirical_logit(col, bins):
    g = tr.groupby(bins)["late"].agg(["sum", "size"])
    x = tr.groupby(bins)[col].mean()
    return [
        {"x": a, "rate": s / n, "logit": np.log((s + 0.5) / (n - s + 0.5)), "n": int(n)}
        for a, s, n in zip(x, g["sum"], g["size"])
    ]


wk = tr["is_weekend"] == 0
g = tr[wk].groupby("hour")["late"].agg(["sum", "size"])
R["logit_by_hour_weekday"] = np.log((g["sum"] + 0.5) / (g["size"] - g["sum"] + 0.5)).round(4).tolist()
g = tr[~wk].groupby("hour")["late"].agg(["sum", "size"])
R["logit_by_hour_weekend"] = np.log((g["sum"] + 0.5) / (g["size"] - g["sum"] + 0.5)).round(4).tolist()
one = sm.Logit(y[wk], sm.add_constant(tr.loc[wk, ["hour"]].astype(float))).fit(disp=0)
R["hour_only_line_weekday"] = one.params.to_dict()
R["logit_by_usual_min"] = empirical_logit(
    "pair_median_min", pd.qcut(tr["pair_median_min"], 10, duplicates="drop")
)

bt = X.copy()
for c, v in {
    "usual_min_10": X["usual_min_10"],
    "usual_miles": X["usual_miles"].clip(lower=0.05),
    "hour": X["hour"] + 1,
}.items():
    bt[f"{c}_xlnx"] = v * np.log(v)
btf = sm.Logit(y, bt).fit(disp=0)
R["box_tidwell_z"] = {c: btf.tvalues[c] for c in bt if c.endswith("xlnx")}
R["box_tidwell_p"] = {c: btf.pvalues[c] for c in bt if c.endswith("xlnx")}

# 2. multicollinearity -------------------------------------------------------------------------
R["vif_naive"] = vif(X)
R["corr_minutes_miles"] = X["usual_min_10"].corr(X["usual_miles"])


def design2(d):
    """Miles replaced by the speed they imply: same information, far less overlap."""
    D = design(d).drop(columns="usual_miles")
    D["usual_mph"] = d["pair_median_miles"] / (d["pair_median_min"] / 60)
    return D


X2 = design2(tr)
fit2 = sm.Logit(y, X2).fit(disp=0)
R["vif_speed"] = vif(X2)
R["speed_coef"] = fit2.params.to_dict()
R["miles_alone_coef"] = sm.Logit(y, X.drop(columns="usual_min_10")).fit(disp=0).params["usual_miles"]
months = [sm.Logit(y[m], X[m]).fit(disp=0) for m in (tr["month"] == 1, tr["month"] == 2, tr["month"] == 3)]
R["naive_coef_by_month"] = [h.params.to_dict() for h in months]
R["naive_se"] = fit.bse.to_dict()
R["speed_se"] = fit2.bse.to_dict()

# 3. independence: rows from one day share its traffic ------------------------------------------
day = tr["pickup_at"].dt.day_of_year
rob = sm.Logit(y, X2).fit(disp=0, cov_type="cluster", cov_kwds={"groups": day})
R["se_ratio_day"] = (rob.bse / fit2.bse).to_dict()
R["days"] = int(day.nunique())
ci = rob.conf_int()
R["odds_ratios"] = {
    c: {"or": np.exp(rob.params[c]), "lo": np.exp(ci.loc[c, 0]), "hi": np.exp(ci.loc[c, 1])}
    for c in X2
    if c != "const"
}
base = rob.predict(X2)
R["avg_change_in_p"] = {}
for c in X2.columns.drop("const"):
    if c in ("weekend", "night", "new_route"):
        d = rob.predict(X2.assign(**{c: 1.0})) - rob.predict(X2.assign(**{c: 0.0}))
    else:
        d = rob.predict(X2.assign(**{c: X2[c] + 1})) - base
    R["avg_change_in_p"][c] = d.mean()

# the repaired model: a curve for hour, separately for weekday and weekend, and for route length --
hours = SplineTransformer(
    n_knots=7, extrapolation="periodic", knots=np.linspace(0, 24, 7).reshape(-1, 1), include_bias=False
)
mins = SplineTransformer(n_knots=5, knots="quantile", include_bias=False, extrapolation="linear")
hours.fit(tr[["hour"]]), mins.fit(tr[["pair_median_min"]])


def design3(d):
    h, m, w = (
        hours.transform(d[["hour"]]),
        mins.transform(d[["pair_median_min"]]),
        d[["is_weekend"]].to_numpy(),
    )
    rest = design2(d)[["usual_mph", "new_route"]].to_numpy()
    return sm.add_constant(np.hstack([h, h * w, w, m, rest]).astype(float))


fit3 = sm.Logit(y.to_numpy(), design3(tr)).fit(disp=0, maxiter=100)
p3 = fit3.predict(design3(va))
R["curved_valid"] = {"auc": roc_auc_score(va["late"], p3), "log_loss": log_loss(va["late"], p3)}
R["speed_valid"] = {
    "auc": roc_auc_score(va["late"], fit2.predict(design2(va))),
    "log_loss": log_loss(va["late"], fit2.predict(design2(va))),
}
R["aic"] = {"straight": fit2.aic, "curved": fit3.aic}

# 4. separation: a level where everyone (or no one) is late -------------------------------------
rare = tr.groupby("pu_borough")["late"].agg(["sum", "size"])
R["late_by_borough_train"] = rare.to_dict("index")
staten = (tr["pu_borough"] == "Staten Island").astype(float)
sep = sm.Logit(y, X2.assign(staten=staten)).fit(disp=0, maxiter=50, warn_convergence=False)
# alpha=1.0 is scikit-learn's default strength (the old C=1). The default lbfgs solver stops early
# here (five rows barely move the average loss) and reports a coefficient near zero, so use an
# exact solver and check it converged.
XS = X2.drop(columns="const").assign(staten=staten)
pen = LogisticRegression(alpha=1.0, solver="newton-cholesky").fit(XS, y)
early = LogisticRegression(alpha=1.0, max_iter=2000).fit(XS, y)
R["separation"] = {
    "coef": sep.params["staten"],
    "se": sep.bse["staten"],
    "penalised_coef": pen.coef_[0][-1],
    "penalised_coef_lbfgs_default_tol": early.coef_[0][-1],
    "lbfgs_iterations": int(early.n_iter_[0]),
}

# 5. influential points -------------------------------------------------------------------------
sub = tr.sample(20_000, random_state=SEED)
xs, ys = X2.loc[sub.index], sub["late"]
glm = sm.GLM(ys, xs, family=sm.families.Binomial()).fit()
cook = glm.get_influence().cooks_distance[0]
order = np.argsort(-cook)
keep = np.ones(len(ys), bool)
keep[order[:20]] = False
glm2 = sm.GLM(ys[keep], xs[keep], family=sm.families.Binomial()).fit()
R["influence"] = {
    "max_cook": cook.max(),
    "share_over_4_over_n": float((cook > 4 / len(ys)).mean()),
    "before": glm.params.to_dict(),
    "after_dropping_20": glm2.params.to_dict(),
    "se": glm.bse.to_dict(),
    "top": sub.iloc[order[:5]][
        ["pu_zone", "duration_min", "pair_median_min", "pair_median_miles", "route_known", "late", "hour"]
    ].to_dict("records"),
}

# 6. sample size: refit on small samples with a fixed number of events per variable --------------
rng = np.random.default_rng(SEED)
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
A, Av, yv = (
    X2.drop(columns="const").to_numpy(),
    design2(va).drop(columns="const").to_numpy(),
    va["late"].to_numpy(),
)
k = A.shape[1]
R["epv"] = {"k": k, "full_epv": float(y.sum() / k)}
for epv in (3, 5, 10, 20, 50):
    n1 = epv * k
    n0 = round(n1 * len(neg) / len(pos))
    rows = []
    for _ in range(200):
        i = np.r_[rng.choice(pos, n1, False), rng.choice(neg, n0, False)]
        m = LogisticRegression(alpha=1e-6, max_iter=2000).fit(A[i], y.to_numpy()[i])
        rows.append(
            (
                m.coef_[0][0],
                roc_auc_score(y.to_numpy()[i], m.predict_proba(A[i])[:, 1]),
                roc_auc_score(yv, m.predict_proba(Av)[:, 1]),
            )
        )
    r = np.array(rows)
    R["epv"][str(epv)] = {
        "n": n1 + n0,
        "or_p5": np.exp(np.quantile(r[:, 0], 0.05)),
        "or_p95": np.exp(np.quantile(r[:, 0], 0.95)),
        "wrong_sign": float((np.sign(r[:, 0]) != np.sign(fit2.params["usual_min_10"])).mean()),
        "auc_own_rows": r[:, 1].mean(),
        "auc_april": r[:, 2].mean(),
    }

save_result(7, {"logit": R})
print({k: R[k] for k in ("naive_valid", "curved_valid", "vif_naive", "vif_speed", "separation", "epv")})
