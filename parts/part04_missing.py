"""Part 4, missing data: the same hole filled several ways, for a linear, a logistic and a tree model.

The route's usual miles is a strong feature we know for every trip. Hide 30% of it by three
mechanisms, fill it back in, and see what each filling costs.
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.metrics import mean_absolute_error as mae
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from taxi.data import SEED, save_result, splits
from taxi.features import ZonePairHistory

HIDE = "pair_median_miles"
FEATS = [HIDE, "pu_median_min", "do_median_min", "sin_hour", "cos_hour", "is_weekend", "pu_manhattan",
         "do_manhattan"]  # fmt: skip


def prepare(d, hist):
    o = hist.transform(d)
    o["over_20"] = (o.duration_min > 20).astype(int)  # a yes/no target that leans on route length
    o["sin_hour"], o["cos_hour"] = np.sin(2 * np.pi * o.hour / 24), np.cos(2 * np.pi * o.hour / 24)
    o["pu_manhattan"] = (o.pu_borough == "Manhattan").astype(float)
    o["do_manhattan"] = (o.do_borough == "Manhattan").astype(float)
    return o[FEATS + ["duration_min", "over_20"]]


def hide(X, how, share=0.30, seed=SEED):
    """MCAR: a coin flip. MAR: depends on an observed column. MNAR: on the hidden value itself."""
    rng = np.random.default_rng(seed)
    drive = {"MCAR": np.zeros(len(X)), "MAR": X["do_median_min"], "MNAR": X[HIDE]}[how]
    rank = pd.Series(np.asarray(drive)).rank(pct=True).to_numpy()
    p = np.full(len(X), share) if how == "MCAR" else share * 3 * rank**2  # averages to `share`
    out = X.copy()
    out.loc[rng.random(len(X)) < p, HIDE] = np.nan
    return out


class GroupMedian(BaseEstimator, TransformerMixin):
    """Fill with the median of rows sharing the same groups, learned in fit."""

    def __init__(self, col=HIDE, by=("pu_manhattan", "do_manhattan")):
        self.col, self.by = col, by

    def fit(self, X, y=None):
        self.all_ = X[self.col].median()
        self.table_ = X.groupby(list(self.by))[self.col].median().rename("fill")
        return self

    def transform(self, X):
        fill = X[list(self.by)].join(self.table_, on=list(self.by))["fill"].fillna(self.all_)
        return X.assign(**{self.col: X[self.col].fillna(fill)})


flag = FunctionTransformer(lambda X: X[[HIDE]].isna().astype(float).to_numpy())
IMPUTERS = {
    "median": SimpleImputer(strategy="median"),
    "zero": SimpleImputer(strategy="constant", fill_value=0),
    "median + flag": SimpleImputer(strategy="median", add_indicator=True),
    "zero + flag": SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
    "group median": GroupMedian(),
    "group median + flag": make_union(GroupMedian(), flag),
    "kNN (k=10)": make_pipeline(StandardScaler(), KNNImputer(n_neighbors=10)),
    "iterative": IterativeImputer(random_state=SEED),
    "iterative + flag": IterativeImputer(random_state=SEED, add_indicator=True),
}

lin = make_pipeline(StandardScaler(), LinearRegression())
logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
tree = lgb.LGBMRegressor(objective="l1", random_state=SEED, n_jobs=2, verbose=-1)


def evaluate(Xa, ya, Xb, yb):
    p = clone(logit).fit(Xa, ya["over_20"]).predict_proba(Xb)[:, 1]
    ols = clone(lin).fit(Xa, ya["duration_min"])
    return {
        "linear_mae": mae(yb["duration_min"], ols.predict(Xb)),
        "min_per_mile": float(ols[-1].coef_[0] / ols[0].scale_[0]),
        "logistic_logloss": log_loss(yb["over_20"], p),
        "logistic_auc": roc_auc_score(yb["over_20"], p),
        "tree_mae": mae(yb["duration_min"], clone(tree).fit(Xa, ya["duration_min"]).predict(Xb)),
    }


if __name__ == "__main__":
    tr, va, _ = splits()
    hist = ZonePairHistory().fit(tr)
    r, runs = {"n_train": 12_000, "n_valid": 12_000, "repeats": 3}, []
    for rep in range(3):  # new rows and a new mask each time
        s = SEED + 10 * rep
        A = prepare(tr.sample(12_000, random_state=s), hist).reset_index(drop=True)
        B = prepare(va.sample(12_000, random_state=s), hist).reset_index(drop=True)
        ya, yb = A[["duration_min", "over_20"]], B[["duration_min", "over_20"]]

        def add(how, name, res):
            runs.extend({"how": how, "imputer": name, "metric": k, "v": v} for k, v in res.items())

        full = evaluate(A[FEATS], ya, B[FEATS], yb)
        gone_col = evaluate(A[FEATS[1:]], ya, B[FEATS[1:]], yb)
        gone_col.pop("min_per_mile")
        for how in ("MCAR", "MAR", "MNAR"):
            Xa, Xb = hide(A[FEATS], how, seed=s), hide(B[FEATS], how, seed=s + 1)
            gone = Xb[HIDE].isna().to_numpy()
            add(how, "full data", full)
            add(how, "column dropped", gone_col)
            add(how, "about the gap", {
                "share_missing": gone.mean(),
                "true_mean_missing": B.loc[gone, HIDE].mean(),
                "true_mean_present": B.loc[~gone, HIDE].mean(),
                "true_sd": A[HIDE].std(),
            })  # fmt: skip
            shifted = hide(B[FEATS], "MCAR", seed=s + 2)  # the reason for the gaps changes later
            for name, imp in IMPUTERS.items():
                t0 = time.perf_counter()
                imp = clone(imp).fit(Xa)
                Fa, Fb = np.asarray(imp.transform(Xa)), np.asarray(imp.transform(Xb))
                sec = time.perf_counter() - t0
                res = evaluate(Fa, ya, Fb, yb)
                if "kNN" in name:  # its output is in standard units: back to miles
                    res["min_per_mile"] /= float(imp[0].scale_[0])
                    Fa = Fa * imp[0].scale_[0]
                res |= {"impute_seconds": sec, "sd_after": float(Fa[:, 0].std())}
                if how == "MNAR" and "kNN" not in name:
                    ols = clone(lin).fit(Fa, ya["duration_min"])
                    res["linear_mae_if_gaps_become_random"] = mae(
                        yb["duration_min"], ols.predict(np.asarray(imp.transform(shifted))))  # fmt: skip
                add(how, name, res)
            g = clone(tree).fit(Xa, ya["duration_min"])
            add(how, "native", {"tree_mae": mae(yb["duration_min"], g.predict(Xb))})
            ok = Xa[HIDE].notna()  # deletion: train on complete rows, but every row needs a prediction
            fill = SimpleImputer(strategy="median").fit(Xa)
            add(how, "delete rows", evaluate(Xa[ok].to_numpy(), ya[ok], fill.transform(Xb), yb))
    try:
        LinearRegression().fit(hide(A[FEATS], "MCAR"), ya["duration_min"])
    except ValueError as e:
        r["error_message"] = str(e)[:200]
    long = pd.DataFrame(runs).groupby(["how", "imputer", "metric"], sort=False)["v"].agg(["mean", "std"])
    for (how, name, metric), v in long.iterrows():
        r.setdefault(how, {}).setdefault(name, {})[metric] = v["mean"]
    r["largest_sd_tree_mae"] = long.xs("tree_mae", level="metric")["std"].max()
    r["largest_sd_linear_mae"] = long.xs("linear_mae", level="metric")["std"].max()
    # paired: how much does the gap between two imputers move from repeat to repeat?
    w = pd.DataFrame(runs).query("metric == 'tree_mae' and imputer in ['native', 'median', 'iterative']")
    w = w.assign(rep=w.groupby(["how", "imputer"]).cumcount()).pivot(
        index=["how", "rep"], columns="imputer", values="v")  # fmt: skip
    r["tree_iterative_minus_native"] = (w["iterative"] - w["native"]).agg(["mean", "min", "max"]).to_dict()
    r["tree_median_minus_native"] = (w["median"] - w["native"]).agg(["mean", "min", "max"]).to_dict()
    for how in ("MCAR", "MAR", "MNAR"):
        print(how, "\n", pd.DataFrame(r[how]).T.round(4).to_string())

    # the real gap: passenger_count, a weak feature
    T, V = hist.transform(tr), hist.transform(va)
    real = ["passenger_count"] + ["pair_median_min", "pair_median_miles", "pu_median_min", "do_median_min",
                                  "hour", "is_weekend", "is_night"]  # fmt: skip
    r["passenger_count"] = {}
    for name, imp in {
        "median": SimpleImputer(strategy="median"),
        "median + flag": SimpleImputer(strategy="median", add_indicator=True),
        "iterative": IterativeImputer(random_state=SEED),
    }.items():
        p = make_pipeline(clone(imp), clone(lin)).fit(T[real], T.duration_min)
        q = make_pipeline(clone(imp), clone(tree)).fit(T[real], T.duration_min)
        r["passenger_count"][name] = {
            "linear_mae": mae(V.duration_min, p.predict(V[real])),
            "tree_mae": mae(V.duration_min, q.predict(V[real])),
        }
    q = clone(tree).fit(T[real], T.duration_min)
    r["passenger_count"]["native"] = {"tree_mae": mae(V.duration_min, q.predict(V[real]))}
    p = clone(lin).fit(T[real[1:]], T.duration_min)
    q = clone(tree).fit(T[real[1:]], T.duration_min)
    r["passenger_count"]["column dropped"] = {
        "linear_mae": mae(V.duration_min, p.predict(V[real[1:]])),
        "tree_mae": mae(V.duration_min, q.predict(V[real[1:]])),
    }
    print(pd.DataFrame(r["passenger_count"]).T.round(4))
    print({k: v for k, v in r.items() if not isinstance(v, dict) or k.startswith("tree")})
    save_result(4, {"missing_experiment": r})
