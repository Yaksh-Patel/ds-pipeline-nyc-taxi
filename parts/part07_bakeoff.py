"""Part 7: baselines and a bake-off on is_late. Train Jan-Mar 2024, scored on April 2024."""

import json
import sys
import time

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier
from part07_common import labelled, plain_columns, shaped_columns, tree_columns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from taxi.data import RESULTS, SEED, save_result

tr, va, te = labelled()
small = tr.sample(50_000, random_state=SEED)


def score(y, p):
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "brier": brier_score_loss(y, p),
        "mean_p": float(np.mean(p)),
    }


def lgbm(**kw):
    return lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=2, random_state=SEED, verbose=-1, **kw
    )


def svm():
    return CalibratedClassifierCV(LinearSVC(C=0.01), cv=3)  # an SVM has no probabilities of its own


# name: (training rows, columns, model)
MODELS = {
    "logistic_plain": (tr, plain_columns(), LogisticRegression(max_iter=500)),
    "logistic_shaped": (tr, shaped_columns(), LogisticRegression(alpha=3.0, max_iter=500)),
    "logistic_shaped_no_flag": (tr, shaped_columns(()), LogisticRegression(alpha=3.0, max_iter=500)),
    "naive_bayes": (tr, plain_columns(), GaussianNB()),
    "knn": (small, plain_columns(), KNeighborsClassifier(200, n_jobs=2)),
    "linear_svm": (small, shaped_columns(), svm()),
    "rbf_svm_approx": (
        small,
        plain_columns(),
        make_pipeline(Nystroem(gamma=0.05, n_components=300, random_state=SEED), StandardScaler(), svm()),
    ),
    "decision_tree": (tr, tree_columns(), DecisionTreeClassifier(min_samples_leaf=300, random_state=SEED)),
    "random_forest": (
        tr,
        tree_columns(),
        RandomForestClassifier(200, min_samples_leaf=20, n_jobs=2, random_state=SEED),
    ),
    "mlp": (
        tr,
        shaped_columns(),
        MLPClassifier((64, 32), alpha=1e-3, batch_size=1024, max_iter=6, random_state=SEED),
    ),
    "xgboost": (
        tr,
        tree_columns(),
        XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, n_jobs=2, random_state=SEED),
    ),
    "lightgbm": (tr, tree_columns(), lgbm()),
    "lightgbm_no_flag": (tr, tree_columns(()), lgbm()),
    "catboost": (
        tr,
        tree_columns(),
        CatBoostClassifier(
            iterations=300, learning_rate=0.1, depth=6, thread_count=2, random_seed=SEED, verbose=0
        ),
    ),
}


def baselines():
    rate = tr["late"].mean()
    by_hour = tr.groupby("hour_of_week")["late"].mean()
    g = tr.groupby(["PULocationID", "DOLocationID"])["late"].agg(["sum", "size"])
    route = ((g["sum"] + 50 * rate) / (g["size"] + 50)).rename("r")  # shrunk towards the overall rate
    return {
        "base_rate": score(va["late"], np.full(len(va), rate)),
        "hour_of_week_rate": score(va["late"], va["hour_of_week"].map(by_hour).fillna(rate)),
        "route_rate": score(
            va["late"], va.join(route, on=["PULocationID", "DOLocationID"])["r"].fillna(rate)
        ),
    }


if __name__ == "__main__":
    f = RESULTS / "part07.json"
    done = json.loads(f.read_text()).get("bakeoff_valid", {}) if f.exists() else {}
    done |= baselines()
    for name in sys.argv[1:] or MODELS:
        data, columns, model = MODELS[name]
        t0 = time.perf_counter()
        m = make_pipeline(columns, model).fit(data, data["late"])
        t1 = time.perf_counter()
        p = m.predict_proba(va)[:, 1]
        t2 = time.perf_counter()
        done[name] = score(va["late"], p) | {"fit_s": t1 - t0, "predict_s": t2 - t1, "rows": len(data)}
        print(name, {k: round(v, 4) for k, v in done[name].items()}, flush=True)
    for k in ("base_rate", "hour_of_week_rate", "route_rate"):
        print(k, {a: round(b, 4) for a, b in done[k].items()})
    months = {"train": tr, "valid": va, "test": te}
    rare = {}
    for k, d in months.items():
        r = d["route_known"] == 0  # under 5 training trips: judged against the pickup zone's median
        rare[k] = {"share_of_trips": r.mean(), "late_rate": d.loc[r, "late"].mean()}
        rare[k] |= {
            "late_rate_known": d.loc[~r, "late"].mean(),
            "share_of_late": d.loc[r, "late"].sum() / d["late"].sum(),
        }
    airport = {
        str(m): g["late"].mean()
        for d in months.values()
        for m, g in d[d["PULocationID"].isin([132, 138])].groupby("month")  # JFK, LaGuardia
    }
    save_result(
        7,
        {
            "bakeoff_valid": done,
            "late_rate": {k: d["late"].mean() for k, d in months.items()},
            "rare_routes": rare,
            "airport_late_rate_by_month": airport,
        },
    )
