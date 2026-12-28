"""Part 10: the same model in other formats. Do they agree, how big are they, how fast?

python -m parts.part10_formats
"""

import json
import os
import shutil
import time

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import skops.io as sio
from mlflow.models import infer_signature
from onnxmltools.convert import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from parts.part10_bundle import zone_boroughs
from taxi.data import TEST, TRAIN, load, save_result
from taxi.features import CAT, NUM
from taxi.model import ARTIFACTS

OUT = ARTIFACTS / "part10"
MODEL = ARTIFACTS / "duration_model.joblib"


def timed(fn, n=300) -> dict:
    fn()
    t = np.empty(n)
    for i in range(n):
        s = time.perf_counter()
        fn()
        t[i] = (time.perf_counter() - s) * 1000
    return {"p50_ms": np.percentile(t, 50), "p95_ms": np.percentile(t, 95)}


def agreement(a, b) -> dict:
    gap = np.abs(np.asarray(a) - np.asarray(b))
    return {"max_gap_min": gap.max(), "mean_gap_min": gap.mean(), "rows": len(gap)}


def formats(m, d) -> dict:
    prepare, booster = m[:-1], m[-1].booster_
    X, truth = prepare.transform(d), m.predict(d)
    r = {}

    # skops: no pickle inside
    try:
        sio.dumps(m)
        r["skops_whole_pipeline"] = "ok"
    except TypeError as e:
        r["skops_whole_pipeline"] = f"{type(e).__name__}: {e}"
    sio.dump(m[1:], OUT / "model.skops")
    unknown = sio.get_untrusted_types(file=OUT / "model.skops")
    back = sio.load(OUT / "model.skops", trusted=unknown)
    r["skops"] = {"must_trust": unknown, "bytes": (OUT / "model.skops").stat().st_size}
    r["skops"] |= agreement(truth, back.predict(m[0].transform(d)))

    # LightGBM's own text file
    booster.save_model(OUT / "booster.txt")
    native = lgb.Booster(model_file=OUT / "booster.txt")
    r["native"] = {"bytes": (OUT / "booster.txt").stat().st_size} | agreement(truth, native.predict(X))

    # ONNX: the trees only; 14 numbers in, minutes out
    proto = convert_lightgbm(
        m[-1], initial_types=[("X", FloatTensorType([None, X.shape[1]]))], target_opset=15
    )
    (OUT / "trees.onnx").write_bytes(proto.SerializeToString())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(OUT / "trees.onnx", options, providers=["CPUExecutionProvider"])
    onnx = lambda A: session.run(None, {"X": A.astype(np.float32)})[0].ravel()
    r["onnx"] = {"bytes": (OUT / "trees.onnx").stat().st_size} | agreement(truth, onnx(X))

    # speed: one row, then a thousand, one thread each
    m[-1].set_params(n_jobs=1)
    one, many = X[:1], X[:1000]
    r["latency"] = {
        "one_row": {
            "features_only": timed(lambda: prepare.transform(d.iloc[:1])),
            "lightgbm_sklearn": timed(lambda: m[-1].predict(one)),
            "lightgbm_booster": timed(lambda: native.predict(one, num_threads=1)),
            "onnxruntime": timed(lambda: onnx(one)),
        },
        "thousand_rows": {
            "features_only": timed(lambda: prepare.transform(d.iloc[:1000]), 100),
            "lightgbm_sklearn": timed(lambda: m[-1].predict(many), 100),
            "onnxruntime": timed(lambda: onnx(many), 100),
        },
    }
    return r


def registry(m, d) -> dict:
    """MLflow: a model with a signature, in a local registry, found by alias."""
    home = OUT / "mlflow"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{home / 'mlflow.db'}")
    mlflow.set_experiment(
        experiment_id=mlflow.create_experiment("part10", artifact_location=(home / "files").as_uri())
    )
    inputs = d[[c for c in NUM + CAT if c in d]].head(5)
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(
            m,
            name="model",
            registered_model_name="taxi-duration",
            signature=infer_signature(inputs, m.predict(inputs)),
            input_example=inputs,
            serialization_format="cloudpickle",
            code_paths=["src/taxi"],
        )
    client = mlflow.MlflowClient()
    client.set_registered_model_alias("taxi-duration", "champion", info.registered_model_version)
    champion = mlflow.pyfunc.load_model("models:/taxi-duration@champion")
    same = agreement(m.predict(d.head(1000)), champion.predict(d[list(inputs)].head(1000)))
    try:
        champion.predict(inputs.drop(columns="VendorID"))
        refused = "accepted"
    except mlflow.MlflowException as e:
        refused = "Model is missing" + str(e).split("Model is missing")[-1].splitlines()[0]
    files = sorted(p.name for p in (home / "files").rglob("*") if p.is_file())
    return {"version": info.registered_model_version, "files": files, "missing_column": refused} | same


def skew(m, d) -> dict:
    """Two real ways the service could build features differently from training."""
    y, right = d["duration_min"], m.predict(d)
    late = d.copy()  # the service reads the clock in UTC: New York + 4 hours in May
    at = late["pickup_at"] + pd.Timedelta(hours=4)
    late["hour"], late["dow"] = at.dt.hour, at.dt.day_of_week
    late["is_weekend"] = (late["dow"] >= 5).astype(int)
    late["is_night"] = ((late["hour"] >= 22) | (late["hour"] < 6)).astype(int)
    default = zone_boroughs()  # pandas turns the borough "N/A" into a missing value
    outside = (d["PULocationID"] == 265) | (d["DOLocationID"] == 265)
    lost = d.assign(pu_borough=d["PULocationID"].map(default), do_borough=d["DOLocationID"].map(default))
    gap = np.abs(m.predict(lost) - right)
    return {
        "mae_right": np.abs(y - right).mean(),
        "mae_utc_clock": np.abs(y - m.predict(late)).mean(),
        "share_moved_over_1_min_utc": (np.abs(m.predict(late) - right) > 1).mean(),
        "na_borough_type": str(type(default[265]).__name__),
        "trips_touching_zone_265": int(outside.sum()),
        "na_borough_max_gap_min": gap.max(),
        "na_borough_mean_gap_on_those": gap[outside].mean(),
    }


def clusters() -> dict:
    """Refit the same clustering with another seed: same groups, different numbers on them."""
    d = load(TRAIN)
    n = d.groupby("PULocationID").size()
    share = pd.crosstab(d["PULocationID"], d["hour"], normalize="index").loc[n[n >= 200].index]
    X = StandardScaler().fit_transform(share)
    a, b = (KMeans(4, n_init=10, random_state=s).fit_predict(X) for s in (0, 1))
    return {"zones": len(X), "adjusted_rand": adjusted_rand_score(a, b), "same_label": (a == b).mean()}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    may = load(TEST)
    model = joblib.load(MODEL)
    r = {"skew": skew(model, may), "clusters": clusters()}
    r["mlflow"] = registry(model, may)
    r["formats"] = formats(model, may)
    save_result(10, r)
    print(json.dumps(r, indent=2, default=float))
