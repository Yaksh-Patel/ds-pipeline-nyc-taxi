"""Part 7: every metric, from the confusion matrix up, then thresholds and calibration.

Model: LightGBM fitted on Jan-Mar 2024. Metrics are on April unless named otherwise; April is
split in two for calibration (1-15 April) and choosing thresholds (16-30 April); May is the test.
"""

import numpy as np
import pandas as pd
from part07_bakeoff import lgbm
from part07_common import ece, labelled, tree_columns
from sklearn import metrics as M
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import make_pipeline

from taxi.data import SEED, save_result

tr, va, te = labelled()
model = make_pipeline(tree_columns(), lgbm()).fit(tr, tr["late"])
y, p = va["late"].to_numpy(), model.predict_proba(va)[:, 1]
yt, pt = te["late"].to_numpy(), model.predict_proba(te)[:, 1]
R = {}


def at(y, p, cut):
    tn, fp, fn, tp = M.confusion_matrix(y, p >= cut).ravel().tolist()
    n = tn + fp + fn + tp
    prec, rec, spec = tp / max(tp + fp, 1), tp / (tp + fn), tn / (tn + fp)
    d = {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / n, "precision": prec, "recall": rec, "specificity": spec,
        "fpr": 1 - spec, "fnr": 1 - rec, "npv": tn / (tn + fn), "fdr": 1 - prec,
        "f1": M.f1_score(y, p >= cut), "f2": M.fbeta_score(y, p >= cut, beta=2),
        "f05": M.fbeta_score(y, p >= cut, beta=0.5),
        "balanced_accuracy": (rec + spec) / 2, "g_mean": (rec * spec) ** 0.5,
        "mcc": M.matthews_corrcoef(y, p >= cut), "kappa": M.cohen_kappa_score(y, p >= cut),
        "jaccard": M.jaccard_score(y, p >= cut), "youden_j": rec + spec - 1, "flagged": (tp + fp) / n,
    }  # fmt: skip
    return d


R["always_on_time_accuracy"] = 1 - y.mean()
cuts = np.round(np.arange(0.01, 0.991, 0.005), 3)
f1s = [M.f1_score(y, p >= c) for c in cuts]
f1_cut = float(cuts[int(np.argmax(f1s))])
R["f1_cut_april"] = f1_cut
R["april"] = {str(c): at(y, p, c) for c in (0.5, f1_cut, 1 / 6)}
R["always_late_f1"] = M.f1_score(y, np.ones_like(y))

# ranking and probability metrics ---------------------------------------------------------------
fpr, tpr, thr = M.roc_curve(y, p)
pr, rc, th = M.precision_recall_curve(y, p)
base = np.full(len(y), y.mean())
ks_i = int(np.argmax(tpr - fpr))
R["ranking"] = {
    "roc_auc": M.roc_auc_score(y, p), "gini": 2 * M.roc_auc_score(y, p) - 1,
    "pr_auc_average_precision": M.average_precision_score(y, p), "pr_auc_trapezoid": M.auc(rc, pr),
    "partial_auc_fpr10": M.roc_auc_score(y, p, max_fpr=0.1),
    "ks": tpr[ks_i] - fpr[ks_i], "ks_cut": thr[ks_i],
    "log_loss": M.log_loss(y, p), "log_loss_base": M.log_loss(y, base),
    "brier": M.brier_score_loss(y, p), "brier_base": M.brier_score_loss(y, base),
    "brier_skill": 1 - M.brier_score_loss(y, p) / M.brier_score_loss(y, base),
    "ece": ece(y, p),
}  # fmt: skip
rng = np.random.default_rng(SEED)
a, b = rng.choice(p[y == 1], 200_000), rng.choice(p[y == 0], 200_000)
R["ranking"]["auc_by_random_pairs"] = float((a > b).mean() + 0.5 * (a == b).mean())
squared = p**2
R["squared"] = {
    "auc": M.roc_auc_score(y, squared),
    "brier": M.brier_score_loss(y, squared),
    "log_loss": M.log_loss(y, squared),
}

order = np.argsort(-p, kind="stable")
cum = np.cumsum(y[order])
R["top"] = {
    str(k): {"cut": p[order[int(len(y) * k) - 1]], "precision": cum[int(len(y) * k) - 1] / (len(y) * k),
             "gain_recall": cum[int(len(y) * k) - 1] / y.sum(),
             "lift": cum[int(len(y) * k) - 1] / (len(y) * k) / y.mean()}
    for k in (0.01, 0.05, 0.10, 0.20, 0.50)
}  # fmt: skip

# curves for the sketches -----------------------------------------------------------------------
gx = np.linspace(0, 1, 41)
R["curves"] = {
    "fpr": gx.tolist(), "tpr": np.interp(gx, fpr, tpr).tolist(),
    "recall": gx.tolist(), "precision": [float(pr[rc >= g].max()) for g in gx],
}  # fmt: skip

# the same model, the same cut, a month with more late trips -------------------------------------
R["may_at_0.5"] = at(yt, pt, 0.5)
R["may_ranking"] = {"roc_auc": M.roc_auc_score(yt, pt), "pr_auc": M.average_precision_score(yt, pt)}

# calibration: fit on 1-15 April, judge on 16-30 April and on May --------------------------------
early = (va["pickup_at"].dt.day <= 15).to_numpy()
cal, pick = va[early], va[~early]


def honest(y, p):
    return {"log_loss": M.log_loss(y, p), "brier": M.brier_score_loss(y, p), "ece": ece(y, p),
            "auc": M.roc_auc_score(y, p), "mean_p": p.mean(), "rate": y.mean()}  # fmt: skip


def reliability(y, p, bins=10):
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return [[float(p[i].mean()), float(y[i].mean())] for i in parts]


weighted = make_pipeline(tree_columns(), lgbm(class_weight="balanced")).fit(tr, tr["late"])
R["calibration"] = {
    "n_cal": len(cal),
    "n_pick": len(pick),
    "rate_cal": cal["late"].mean(),
    "rate_pick": pick["late"].mean(),
}
fitted = {}
for name, m in (("plain", model), ("class_weight", weighted)):
    versions = {"raw": m}
    for method in ("sigmoid", "isotonic"):
        versions[method] = CalibratedClassifierCV(FrozenEstimator(m), method=method).fit(cal, cal["late"])
    for v, mm in versions.items():
        q, qt = mm.predict_proba(pick)[:, 1], mm.predict_proba(te)[:, 1]
        fitted[name, v] = mm
        R["calibration"][f"{name}_{v}"] = {
            "late_april": honest(pick["late"], q), "may": honest(te["late"], qt),
            "reliability_late_april": reliability(pick["late"].to_numpy(), q),
        }  # fmt: skip

# cost: a needless warning costs 1, an unannounced late trip costs 5 -------------------------------
C_FP, C_FN = 1, 5
final = fitted["plain", "sigmoid"]
q, qt = final.predict_proba(pick)[:, 1], final.predict_proba(te)[:, 1]
yq = pick["late"].to_numpy()


def cost(y, p, cut):
    flag = p >= cut
    return 1000 * (C_FP * (flag & (y == 0)).sum() + C_FN * (~flag & (y == 1)).sum()) / len(y)


grid = np.round(np.arange(0.01, 0.80, 0.01), 2)
curve = [cost(yq, q, c) for c in grid]
theory = C_FP / (C_FP + C_FN)
R["cost"] = {
    "theory_cut": theory, "best_cut_late_april": float(grid[int(np.argmin(curve))]),
    "grid": grid.tolist(), "curve": curve,
    "late_april": {"theory": cost(yq, q, theory), "best": min(curve), "at_0.5": cost(yq, q, 0.5),
                   "never": cost(yq, q, 2), "always": cost(yq, q, -1)},
    "may": {"theory": cost(yt, qt, theory), "best_from_april": cost(yt, qt, float(grid[int(np.argmin(curve))])),
            "at_0.5": cost(yt, qt, 0.5), "never": cost(yt, qt, 2), "always": cost(yt, qt, -1)},
    "late_april_at_theory": at(yq, q, theory), "may_at_theory": at(yt, qt, theory),
    "may_at_0.5": at(yt, qt, 0.5),
}  # fmt: skip
R["test_may"] = honest(yt, qt) | {"pr_auc": M.average_precision_score(yt, qt)}


# segments: calibrated model at the cost threshold. 16-30 April is where to look for what to fix;
# May only shows whether the same picture holds a month later.
def segments(d, p):
    t = d.assign(p=p, flag=p >= theory)
    t["airport"] = np.where(t["PULocationID"].isin([132, 138]), "airport pickup", "other pickup")
    t["when"] = pd.cut(t["hour"], [-1, 5, 11, 17, 23], labels=["00-05", "06-11", "12-17", "18-23"]).astype(
        str
    )
    t["route"] = np.where(t["route_known"] == 1, "known route", "rare route")
    t["borough"] = t["pu_borough"].where(
        t["pu_borough"].isin(["Manhattan", "Queens", "Brooklyn", "Bronx"]), "other"
    )
    out = {}
    for col in ("route", "airport", "when", "borough"):
        for v, g in t.groupby(col):
            out[v] = {
                "n": len(g), "late_rate": g["late"].mean(), "mean_p": g["p"].mean(),
                "auc": M.roc_auc_score(g["late"], g["p"]),
                "precision": g.loc[g["flag"], "late"].mean(), "recall": g.loc[g["late"] == 1, "flag"].mean(),
                "share_of_late": g["late"].sum() / t["late"].sum(),
            }  # fmt: skip
    return out


R["segments_late_april"] = segments(pick, q)
R["segments_may"] = segments(te, qt)

# how much of the score is the label's quirk? Routes with under 5 training trips are judged against
# the pickup zone's median, so half of them count as late. Score the raw model on each group alone.
known = (va["route_known"] == 1).to_numpy()
R["known_routes_april"] = {
    "auc_flag_alone": M.roc_auc_score(y, 1 - va["route_known"]),
    "all": {"n": len(y), "rate": y.mean(), "auc": M.roc_auc_score(y, p),
            "pr_auc": M.average_precision_score(y, p), "log_loss": M.log_loss(y, p)},
}  # fmt: skip
for name, k in (("known", known), ("rare", ~known)):
    R["known_routes_april"][name] = {
        "n": int(k.sum()), "rate": y[k].mean(), "auc": M.roc_auc_score(y[k], p[k]),
        "pr_auc": M.average_precision_score(y[k], p[k]), "log_loss": M.log_loss(y[k], p[k]),
        "log_loss_base": M.log_loss(y[k], np.full(k.sum(), y[k].mean())),
    }  # fmt: skip
R["accuracy_at_f1_cut_vs_always_on_time"] = [R["april"][str(f1_cut)]["accuracy"], 1 - y.mean()]

save_result(7, {"metrics": R})
if __name__ == "__main__":
    import json

    skip = {"curves"}
    print(json.dumps({k: v for k, v in R.items() if k not in skip}, indent=1, default=float))
