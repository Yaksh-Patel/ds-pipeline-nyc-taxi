"""Part 4, everything in one safe container: fitted on Jan-Mar, scored once on April."""

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from taxi.data import SEED, save_result, splits
from taxi.features import ZonePairHistory


def zero_to_missing(X):
    """A taxi with 0 passengers is an unfilled form, so treat it as a gap."""
    return X.replace(0, np.nan)


prep = ColumnTransformer(
    [
        ("skewed", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()),
         ["pair_median_min", "pair_median_miles"]),
        ("people", make_pipeline(FunctionTransformer(zero_to_missing),
                                 SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         ["passenger_count"]),
        ("zones", make_pipeline(TargetEncoder(target_type="continuous", random_state=SEED), StandardScaler()),
         ["PULocationID", "DOLocationID"]),
        ("few levels", OneHotEncoder(handle_unknown="ignore"), ["VendorID", "pu_borough", "do_borough", "hour", "dow"]),
    ]
)  # fmt: skip
linear = Pipeline([("history", ZonePairHistory()), ("prep", prep), ("model", Ridge())])

if __name__ == "__main__":
    train, valid, _ = splits()
    linear.fit(train, train["duration_min"])
    april = mean_absolute_error(valid["duration_min"], linear.predict(valid))
    in_time = train.sort_values("pickup_at")
    folds = -cross_val_score(linear, in_time, in_time["duration_min"], cv=TimeSeriesSplit(4),
                             scoring="neg_mean_absolute_error")  # fmt: skip
    # a gap at prediction time in a column that had none in training
    g = np.random.default_rng(SEED)
    X = g.normal(5, 1, (5000, 1))
    t = lgb.LGBMRegressor(verbose=-1, n_jobs=2).fit(X, X[:, 0] * 3)
    nan, zero = t.predict(np.array([[np.nan]]))[0], t.predict(np.array([[0.0]]))[0]
    # categories that turn up after training: April pickup zones the training sample never saw
    new_zones = len(set(valid["PULocationID"]) - set(train["PULocationID"]))
    print(april, folds, linear[:-1].transform(valid).shape, nan, zero, new_zones)
    save_result(4, {"container": {
        "april_mae": april, "fold_mae": folds.tolist(), "columns_out": linear[:-1].transform(valid).shape[1],
        "lightgbm_unseen_nan_equals_zero": bool(nan == zero),
        "april_pickup_zones_unseen_in_training": new_zones}})  # fmt: skip
