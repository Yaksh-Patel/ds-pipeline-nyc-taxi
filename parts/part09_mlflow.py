"""Part 9: track a small search with MLflow. Local SQLite store, nothing to host.

python parts/part09_mlflow.py
mlflow ui --backend-store-uri sqlite:///artifacts/part09/mlflow.db
"""

import mlflow
import numpy as np
import optuna
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error

from taxi.data import AT_PICKUP, ROOT, SEED, TRAIN, VALID, load, save_result
from taxi.model import make_pipeline

STORE, Y = ROOT / "artifacts/part09", "duration_min"
STORE.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(f"sqlite:///{STORE}/mlflow.db")
if mlflow.get_experiment_by_name("taxi-duration") is None:
    mlflow.create_experiment("taxi-duration", artifact_location=(STORE / "mlartifacts").as_uri())
mlflow.set_experiment("taxi-duration")
optuna.logging.set_verbosity(optuna.logging.WARNING)

train, april = load(TRAIN).sample(20_000, random_state=SEED), load(VALID)


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
    }
    with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
        pipe = make_pipeline(**params).set_params(model__n_jobs=2).fit(train, train[Y])
        mae = mean_absolute_error(april[Y], pipe.predict(april))
        mlflow.log_params(params)
        mlflow.log_metric("valid_mae", mae)
    return mae


with mlflow.start_run(run_name="optuna-tpe") as parent:
    mlflow.set_tags({"train_months": "2024-01..03", "valid_month": "2024-04", "rows": len(train)})
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=8)
    mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
    mlflow.log_metric("best_valid_mae", study.best_value)
    mlflow.log_dict(study.best_params, "best_params.json")  # any file can be an artefact

    best = make_pipeline(**study.best_params).set_params(model__n_jobs=2).fit(train, train[Y])
    example = april[AT_PICKUP].head(3)
    info = mlflow.sklearn.log_model(
        best, name="model", signature=infer_signature(example, best.predict(example)), input_example=example,
        serialization_format="cloudpickle",
    )  # fmt: skip

runs = mlflow.search_runs(filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
                          order_by=["metrics.valid_mae ASC"])  # fmt: skip
print(runs[["tags.mlflow.runName", "metrics.valid_mae", "params.num_leaves", "params.n_estimators"]].head(3))
again = mlflow.pyfunc.load_model(info.model_uri)
gap = np.abs(again.predict(april[AT_PICKUP].head(1000)) - best.predict(april.head(1000))).max()
print(info.model_uri, info.signature, "largest difference after reload:", gap)
save_result(9, {"mlflow": {"version": mlflow.__version__, "child_runs": len(runs), "best_valid_mae": study.best_value,
                           "reload_max_diff": gap, "signature": info.signature.to_dict()}})  # fmt: skip
