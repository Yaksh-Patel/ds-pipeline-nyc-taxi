"""Part 4, scaling, skew and categories: which models notice."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error as mae
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,  # fmt: skip
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from taxi.data import SEED, save_result, splits
from taxi.features import ZonePairHistory

tr, va, _ = splits()
hist = ZonePairHistory().fit(tr)
T = hist.transform(tr).sample(30_000, random_state=SEED).reset_index(drop=True)
V = hist.transform(va).sample(30_000, random_state=SEED).reset_index(drop=True)
for f in (T, V):
    f["pair_median_feet"] = f["pair_median_miles"] * 5280
y, z = T["duration_min"], V["duration_min"]
r = {"n_train": len(T), "n_valid": len(V)}
tree = lgb.LGBMRegressor(objective="l1", random_state=SEED, n_jobs=2, verbose=-1)

# --- scaling: one column in feet, so the units are silly on purpose ------------------
cols = ["pair_median_feet", "pu_median_min", "do_median_min", "hour", "is_weekend"]
scalers = {"raw": None, "standard": StandardScaler(), "min-max": MinMaxScaler(), "robust": RobustScaler()}
models = {
    "kNN (k=25)": KNeighborsRegressor(25, n_jobs=2),
    "lasso (alpha=1)": Lasso(alpha=1.0),
    "ridge (alpha=1)": Ridge(alpha=1.0),
    "linear": LinearRegression(),
    "LightGBM": tree,
}
r["scaling"] = {}
for name, m in models.items():
    r["scaling"][name] = {}
    for s, sc in scalers.items():
        p = make_pipeline(sc, m) if sc is not None else m
        r["scaling"][name][s] = mae(z, p.fit(T[cols], y).predict(V[cols]))
late = (y > 20).astype(int)
its = {}
for s, sc in scalers.items():
    m = LogisticRegression(max_iter=5000)
    (make_pipeline(sc, m) if sc is not None else m).fit(T[cols], late)
    its[s] = int(m.n_iter_[0])
r["logistic_iterations"] = its
print(pd.DataFrame(r["scaling"]).T.round(3), its)

# --- skew ------------------------------------------------------------------------------
miles = T[["trip_distance"]]
pt = {k: PowerTransformer(method=k).fit(miles) for k in ("box-cox", "yeo-johnson")}
r["skew_trip_distance"] = {
    "raw": miles["trip_distance"].skew(),
    "log": np.log(miles["trip_distance"]).skew(),
    "log1p": np.log1p(miles["trip_distance"]).skew(),
    **{k: float(pd.Series(v.transform(miles)[:, 0]).skew()) for k, v in pt.items()},
    **{k + "_lambda": float(v.lambdas_[0]) for k, v in pt.items()},
}
r["skew_effect_on_linear"] = {}
for k, f in {"raw": None, "log1p": FunctionTransformer(np.log1p), "yeo-johnson": PowerTransformer()}.items():
    p = make_pipeline(ColumnTransformer([("m", f or "passthrough", ["pair_median_miles"])],
                      remainder="passthrough"), LinearRegression())  # fmt: skip
    c = ["pair_median_miles", *cols[1:]]
    q = make_pipeline(p[0], tree)
    r["skew_effect_on_linear"][k] = {
        "linear_mae": mae(z, p.fit(T[c], y).predict(V[c])),
        "tree_mae": mae(z, q.fit(T[c], y).predict(V[c])),
    }
print(r["skew_trip_distance"], r["skew_effect_on_linear"])

# --- categories: two zone columns, nothing else but time ----------------------------------
zones, time = ["PULocationID", "DOLocationID"], ["hour", "is_weekend", "is_night"]
S, W = (
    T[zones + time].astype({c: "object" for c in zones}),
    V[zones + time].astype({c: "object" for c in zones}),
)


class Frequency(FunctionTransformer):
    def fit(self, X, y=None):
        self.maps_ = {c: X[c].value_counts(normalize=True) for c in X}
        self.func = lambda X: np.column_stack([X[c].map(self.maps_[c]).fillna(0).to_numpy(float) for c in X])
        return self


def as_tokens(X):
    return [[f"{c}={v}" for c, v in zip(X.columns, row)] for row in X.to_numpy()]


encoders = {
    "ordinal (zone id as a number)": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "one-hot": OneHotEncoder(handle_unknown="ignore", min_frequency=20),
    "hashing (64 columns)": make_pipeline(
        FunctionTransformer(as_tokens), FeatureHasher(64, input_type="string")
    ),
    "frequency": Frequency(),
    "target (cross-fitted)": TargetEncoder(target_type="continuous", random_state=SEED),
}
r["encoding"] = {}
for name, e in encoders.items():
    pre = ColumnTransformer([("z", e, zones), ("t", StandardScaler(), time)])
    A, B = pre.fit_transform(S, y), pre.transform(W)
    lin = Ridge(alpha=1.0).fit(A, y)
    A2, B2 = (M.astype(np.float32) for M in (A, B))
    r["encoding"][name] = {
        "columns": A.shape[1] - 3,
        "ridge_mae": mae(z, lin.predict(B)),
        "tree_mae": mae(z, tree.fit(A2, y).predict(B2)),
    }
C, D = S.copy(), W.copy()
for c in zones:
    cats = sorted(C[c].unique())
    C[c], D[c] = pd.Categorical(C[c], cats), pd.Categorical(D[c], cats)
r["encoding"]["native categories (LightGBM)"] = {"columns": 2, "tree_mae": mae(z, tree.fit(C, y).predict(D))}
print(pd.DataFrame(r["encoding"]).T.round(3))

# --- target encoding done wrong: route = pickup + drop-off, thousands of rare levels ------------
rt, rv = (f[zones].astype(str).agg("-".join, axis=1).to_frame("route") for f in (T, V))
r["route_levels"] = {
    "levels": int(rt.route.nunique()),
    "seen_once": float((rt.route.value_counts() == 1).mean()),
}
naive_map = y.groupby(rt.route).mean()
naive_t = rt.route.map(naive_map).to_frame()
naive_v = rv.route.map(naive_map).fillna(y.mean()).to_frame()
te = TargetEncoder(target_type="continuous", random_state=SEED)
oof_t, oof_v = te.fit_transform(rt, y), te.transform(rv)
r["route_target_encoding"] = {}
for k, (a, b) in {"naive": (naive_t.to_numpy(), naive_v.to_numpy()), "cross-fitted": (oof_t, oof_v)}.items():
    r["route_target_encoding"][k] = {
        m_name: {"train": mae(y, m.fit(a, y).predict(a)), "valid": mae(z, m.predict(b))}
        for m_name, m in {"linear": LinearRegression(), "tree": tree}.items()
    }
print(r["route_levels"], r["route_target_encoding"])
save_result(4, {"transform": r})
