"""Part 6: the bake-off. Same 100,000 training trips, same validation month (April 2024).

    OMP_NUM_THREADS=2 python parts/part06_models.py

Then part06_loss_check.py (squared against absolute loss) and part06_metrics_intervals.py.
"""

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, GammaRegressor, HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from taxi.data import SEED, save_result, splits
from taxi.features import CAT, NUM, ZonePairHistory

warnings.filterwarnings("ignore", message="X does not have valid feature names")
train, valid, _ = splits()  # the test month stays closed until Part 9
train = train.sample(100_000, random_state=SEED).sort_values("pickup_at").reset_index(drop=True)
y, y_va = train["duration_min"], valid["duration_min"]

# --- three ways to prepare the same columns ------------------------------------------------
CYCLE = ["hour", "dow"]
SMOOTH = ["pair_median_min", "pair_median_miles", "pu_median_min", "do_median_min"]
FLAGS = ["is_weekend", "is_night", "passenger_count"]
one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)
scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

linear_cols = ColumnTransformer([("num", scale, SMOOTH + FLAGS), ("cat", one_hot, CYCLE + CAT)])
spline_cols = ColumnTransformer(
    [
        ("smooth", make_pipeline(StandardScaler(), SplineTransformer(n_knots=6, knots="quantile")), SMOOTH),
        ("num", scale, FLAGS),
        ("cat", one_hot, CYCLE + CAT),
    ]
)
small_cols = ColumnTransformer(  # distance-based models: few, scaled columns, no 260-level zones
    [("num", scale, NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), ["pu_borough", "do_borough"])]
)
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


def pipe(columns, model):
    return Pipeline([("history", ZonePairHistory()), ("columns", clone(columns)), ("model", model)])


J = {"n_jobs": 2, "random_state": SEED}
MODELS = {
    "linear regression": pipe(linear_cols, LinearRegression()),
    "ridge": pipe(linear_cols, Ridge(alpha=10)),
    "lasso": pipe(linear_cols, Lasso(alpha=0.01, max_iter=5000)),
    "elastic net": pipe(linear_cols, ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000)),
    "huber": pipe(linear_cols, HuberRegressor(max_iter=1000)),
    "gamma GLM (log link)": pipe(spline_cols, GammaRegressor(alpha=0.001, solver="newton-cholesky")),
    "splines + ridge": pipe(spline_cols, Ridge(alpha=10)),
    "k nearest neighbours": pipe(small_cols, KNeighborsRegressor(n_neighbors=50, n_jobs=2)),
    "SVR (RBF), 15k rows": pipe(small_cols, SVR(C=10, epsilon=1.0, cache_size=1000)),
    "decision tree": pipe(tree_cols, DecisionTreeRegressor(min_samples_leaf=100, random_state=SEED)),
    "random forest": pipe(tree_cols, RandomForestRegressor(200, min_samples_leaf=10, max_features=0.5, **J)),
    "neural net (MLP)": pipe(
        linear_cols,
        TransformedTargetRegressor(
            MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, batch_size=512, random_state=SEED),
            transformer=StandardScaler(),
        ),
    ),
    "XGBoost, squared": pipe(tree_cols, XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=8, **J)),
    "CatBoost, squared": pipe(
        tree_cols,
        CatBoostRegressor(
            iterations=1000,
            learning_rate=0.1,
            depth=8,
            verbose=0,
            allow_writing_files=False,
            thread_count=2,
            random_seed=SEED,
        ),
    ),
    "LightGBM, squared": pipe(
        tree_cols, lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, verbose=-1, **J)
    ),
    "LightGBM, absolute": pipe(
        tree_cols,
        lgb.LGBMRegressor(
            objective="l1", n_estimators=500, learning_rate=0.05, num_leaves=63, verbose=-1, **J
        ),
    ),
}
history = ZonePairHistory().fit(train)
pred = {
    "overall mean": np.full(len(valid), y.mean()),
    "overall median": np.full(len(valid), y.median()),
    "route median": history.transform(valid)["pair_median_min"].to_numpy(),
}
times = {k: (0.0, 0.0) for k in pred}
for name, model in MODELS.items():
    rows = train.sample(15_000, random_state=SEED) if name.startswith("SVR") else train
    t0 = time.process_time()  # CPU seconds, all threads: comparable on a busy machine
    model.fit(rows, rows["duration_min"])
    t1 = time.process_time()
    pred[name] = model.predict(valid)
    times[name] = (t1 - t0, time.process_time() - t1)
    print(f"{name:24s} MAE {mean_absolute_error(y_va, pred[name]):.2f}  fit {t1 - t0:.1f}s", flush=True)

table = pd.DataFrame(
    {
        k: {
            "mae": mean_absolute_error(y_va, p),
            "rmse": root_mean_squared_error(y_va, p),
            "r2": r2_score(y_va, p),
            "bias": float((y_va - p).mean()),
            "cpu_fit_s": times[k][0],
            "cpu_predict_s": times[k][1],
        }
        for k, p in pred.items()
    }
).T
print(table.round(2).to_string())
pd.DataFrame({"y": y_va, "pickup_at": valid["pickup_at"], **pred}).to_parquet(
    "artifacts/part06_valid_predictions.parquet"
)
save_result(6, {"bakeoff_valid_april": table.to_dict("index")})

# --- a small stack: ridge on top of three different kinds of model ------------------------------
t0 = time.process_time()
stack = StackingRegressor(
    [(k, MODELS[k]) for k in ("splines + ridge", "random forest", "LightGBM, squared")],
    final_estimator=Ridge(positive=True, alpha=1.0),
    cv=3,
).fit(train, y)
p = stack.predict(valid)
save_result(
    6,
    {
        "stack": {
            "mae": mean_absolute_error(y_va, p),
            "rmse": root_mean_squared_error(y_va, p),
            "cpu_fit_s": time.process_time() - t0,
            "weights": stack.final_estimator_.coef_.tolist(),
        }
    },
)

# --- cross-validation that respects time ---------------------------------------------------------
cv = {}
for name in ("ridge", "LightGBM, squared", "LightGBM, absolute"):
    cv[name] = []
    for past, future in TimeSeriesSplit(n_splits=5).split(train):
        m = clone(MODELS[name]).fit(train.iloc[past], y.iloc[past])
        cv[name].append(mean_absolute_error(y.iloc[future], m.predict(train.iloc[future])))
    print(name, np.round(cv[name], 2))
save_result(6, {"cv_mae": cv})

# squared or absolute loss for LightGBM, with more trees and the final settings: part06_loss_check.py
