"""Part 13c: structured logs, a prediction store and Prometheus metrics around the model.

python parts/part13_service.py
"""

import json
import logging
import sqlite3
import time
import uuid
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from taxi.data import AT_PICKUP, ROOT, SEED, load, save_result

MODEL_VERSION = "duration-2024-04"
OUT = ROOT / "artifacts/part13"
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- structured logs
class JsonFormatter(logging.Formatter):
    def format(self, record):
        line = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line, default=str)


log = logging.getLogger("taxi.service")
log.setLevel(logging.INFO)
log.propagate = False
handler = logging.FileHandler(OUT / "service.log", mode="w")
handler.setFormatter(JsonFormatter())
log.addHandler(handler)

# ---------------------------------------------------------------- metrics
REQUESTS = Counter("predict_requests_total", "Prediction requests", ["status"])
LATENCY = Histogram(
    "predict_latency_seconds",
    "Time spent answering /predict",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTED = Histogram(
    "predicted_minutes", "What the model is saying", buckets=(5, 10, 15, 20, 30, 45, 60, 90)
)
MISSING = Counter("feature_missing_total", "Missing inputs", ["feature"])
MODEL_INFO = Gauge("model_info", "Which model is loaded (always 1)", ["version"])
MODEL_INFO.labels(MODEL_VERSION).set(1)

# ---------------------------------------------------------------- prediction store
db = sqlite3.connect(OUT / "predictions.db", check_same_thread=False)
db.executescript("""
DROP TABLE IF EXISTS predictions; DROP TABLE IF EXISTS outcomes;
CREATE TABLE predictions (request_id TEXT PRIMARY KEY, trip_id TEXT, made_at TEXT,
  model_version TEXT, features TEXT, predicted_min REAL);
CREATE TABLE outcomes (trip_id TEXT PRIMARY KEY, ended_at TEXT, duration_min REAL);
""")

model = joblib.load(ROOT / "artifacts/duration_model.joblib").set_params(model__n_jobs=1)
app = FastAPI()


@app.post("/predict")
def predict(trip: dict, request: Request):
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    start, status = time.perf_counter(), "error"
    try:
        x = {c: trip.get(c) for c in AT_PICKUP}
        for c, v in x.items():
            if v is None:
                MISSING.labels(c).inc()
        row = pd.DataFrame([x]).astype({"passenger_count": "float64"})
        minutes = float(model.predict(row)[0])
        db.execute(
            "INSERT INTO predictions VALUES (?,?,?,?,?,?)",
            (
                request_id,
                trip["trip_id"],
                datetime.now(UTC).isoformat(),
                MODEL_VERSION,
                json.dumps(x),
                minutes,
            ),
        )
        PREDICTED.observe(minutes)
        status = "ok"
        return {"request_id": request_id, "minutes": round(minutes, 1), "model": MODEL_VERSION}
    except Exception:
        log.exception("predict_failed", extra={"fields": {"request_id": request_id}})
        raise
    finally:
        took = time.perf_counter() - start
        LATENCY.observe(took)
        REQUESTS.labels(status).inc()
        log.info(
            "predict",
            extra={
                "fields": {
                    "request_id": request_id,
                    "model": MODEL_VERSION,
                    "status": status,
                    "latency_ms": round(1000 * took, 1),
                }
            },
        )


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def main(n=1000):
    d = load(["2024-06"]).sample(n, random_state=SEED).reset_index(drop=True)
    client = TestClient(app, raise_server_exceptions=False)
    took = []
    for i, r in enumerate(json.loads(d[AT_PICKUP].to_json(orient="records"))):
        t = time.perf_counter()
        client.post("/predict", json=r | {"trip_id": f"t{i}"}).raise_for_status()
        took.append(1000 * (time.perf_counter() - t))
    bad = client.post("/predict", json={"trip_id": "broken", "PULocationID": "JFK"}).status_code

    # half the trips have finished: their outcomes arrive, keyed by trip_id
    d["trip_id"] = [f"t{i}" for i in range(n)]
    done = d.iloc[: n // 2]
    ended = done.pickup_at + pd.to_timedelta(done.duration_min, unit="min")
    db.executemany(
        "INSERT INTO outcomes VALUES (?,?,?)",
        zip(done.trip_id, ended.astype(str), done.duration_min.astype(float), strict=True),
    )
    live = db.execute("""
        SELECT p.model_version, count(*) AS predictions, count(o.trip_id) AS labelled,
               avg(abs(o.duration_min - p.predicted_min)) AS mae,
               avg(o.duration_min - p.predicted_min) AS bias
        FROM predictions p LEFT JOIN outcomes o USING (trip_id) GROUP BY 1""").fetchone()
    db.commit()
    lines = (OUT / "service.log").read_text().splitlines()
    text = client.get("/metrics").text
    print(
        "\n".join(x for x in text.splitlines() if x.startswith(("predict", "feature_missing", "model_info")))
    )
    print(lines[0])
    print(lines[-1][:300])
    print(live, bad)
    save_result(
        13,
        {
            "service": {
                "requests": n,
                "bad_status": bad,
                "p50_ms": np.percentile(took, 50),
                "p95_ms": np.percentile(took, 95),
                "p99_ms": np.percentile(took, 99),
                "mean_ms": np.mean(took),
                "joined": dict(zip(("version", "predictions", "labelled", "mae", "bias"), live, strict=True)),
                "log_line": lines[0],
                "log_bytes": len(lines[0]),
            }
        },
    )


if __name__ == "__main__":
    main()
