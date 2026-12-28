"""The one model Parts 9-13 package, deploy, automate and monitor: trip duration, LightGBM.

python -m taxi.model tune     # the Optuna study that chose FINAL_PARAMS
python -m taxi.model          # fit on train, report MAE, save artifacts/
"""

from __future__ import annotations

import sys

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from taxi.data import ROOT, SEED, save_result, splits
from taxi.features import CAT, NUM, ZonePairHistory

ARTIFACTS = ROOT / "artifacts"
FINAL_PARAMS: dict = {
    "n_estimators": 500,
    "learning_rate": 0.1022,
    "num_leaves": 182,
    "min_child_samples": 21,
    "colsample_bytree": 0.6416,
    "reg_lambda": 0.0018,
}  # from `tune`, 25 trials, validation month only


def make_pipeline(**params) -> Pipeline:
    """Raw pickup columns in, minutes out. History features are fitted inside the pipeline."""
    pre = ColumnTransformer(
        [
            ("num", "passthrough", NUM),  # LightGBM handles missing values itself
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
                ),
                CAT,
            ),
        ]
    )
    model = lgb.LGBMRegressor(objective="l1", random_state=SEED, n_jobs=4, verbose=-1, **params)
    return Pipeline([("history", ZonePairHistory()), ("columns", pre), ("model", model)])


def fit_final(frames: list[pd.DataFrame]) -> Pipeline:
    d = pd.concat(frames, ignore_index=True)
    return make_pipeline(**FINAL_PARAMS).fit(d, d["duration_min"])


def tune(trials: int = 25) -> dict:
    import optuna

    tr, va, _ = splits()

    def objective(t):
        p = {
            "n_estimators": t.suggest_int("n_estimators", 200, 800, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 10, 200, log=True),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
        m = make_pipeline(**p).fit(tr, tr["duration_min"])
        return mean_absolute_error(va["duration_min"], m.predict(va))

    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    s.optimize(objective, n_trials=trials)
    return {"value": s.best_value, "params": s.best_params}


if __name__ == "__main__":
    if "tune" in sys.argv:
        print(tune())
        raise SystemExit
    tr, va, te = splits()
    y = "duration_min"
    base = tr[y].median()
    route = ZonePairHistory().fit(tr)
    m = fit_final([tr])
    default = make_pipeline().fit(tr, tr[y])
    r = {"rows": {"train": len(tr), "valid": len(va), "test": len(te)}}
    for name, d in (("valid", va), ("test", te)):
        r[name] = {
            "mae_overall_median": mean_absolute_error(d[y], [base] * len(d)),
            "mae_route_median": mean_absolute_error(d[y], route.transform(d)["pair_median_min"]),
            "mae_lightgbm_default": mean_absolute_error(d[y], default.predict(d)),
            "mae_final_params": mean_absolute_error(d[y], m.predict(d)),
        }
    final = fit_final([tr, va])
    r["test"]["mae_final_refit_train_plus_valid"] = mean_absolute_error(te[y], final.predict(te))
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(final, ARTIFACTS / "duration_model.joblib")
    save_result(0, r)
    print(r)
