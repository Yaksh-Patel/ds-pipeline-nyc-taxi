"""Part 10: run the real service and time it. Needs `python -m parts.part10_bundle` first.

python -m parts.part10_latency
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from service.app import PredictResponse, Trip
from service.bundle import load, to_frame
from taxi.data import ROOT, TEST, save_result
from taxi.data import load as months

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"

# The same slow call behind `def` and `async def`, next to a health check
BLOCKING = """
import time
from fastapi import FastAPI
app = FastAPI()

def slow_model():
    time.sleep(0.5)      # stands in for a big batch prediction
    return {"done": True}

@app.get("/health")
async def health(): return {"status": "ok"}

@app.get("/good")
def good(): return slow_model()          # FastAPI runs this in a worker thread

@app.get("/bad")
async def bad(): return slow_model()     # this holds the event loop: nobody else is served
"""


@contextmanager
def server(app: str, cwd=ROOT, workers: int = 1):
    cmd = [sys.executable, "-m", "uvicorn", app, "--port", str(PORT), "--log-level", "warning"]
    began = time.perf_counter()
    p = subprocess.Popen(
        cmd + ["--workers", str(workers)], cwd=cwd, env=os.environ | {"PYTHONPATH": str(cwd)}
    )
    try:
        while True:
            try:
                httpx.get(f"{URL}/health")
                break
            except httpx.TransportError:
                if p.poll() is not None or time.perf_counter() - began > 60:
                    raise
                time.sleep(0.05)
        yield time.perf_counter() - began
    finally:
        p.terminate()
        p.wait()


def requests(n: int) -> list[dict]:
    d = months(TEST).sample(n, random_state=1)
    return [
        {
            "pickup_zone": int(t.PULocationID),
            "dropoff_zone": int(t.DOLocationID),
            "pickup_at": t.pickup_at.isoformat(),
            "vendor_id": int(t.VendorID),
            "passenger_count": None if np.isnan(t.passenger_count) else int(t.passenger_count),
        }
        for t in d.itertuples()
    ]


def pct(ms) -> dict:
    return {f"p{q}_ms": float(np.percentile(ms, q)) for q in (50, 95, 99)}


def inside_one_request(trips: list[dict]) -> dict:
    """Where the time goes, step by step, without the network."""
    b = load(ROOT / "artifacts/part10/bundle")
    m = b.model.set_params(model__n_jobs=1)
    steps = {
        k: []
        for k in ("read and check JSON", "build columns", "route history", "encode", "LightGBM", "write JSON")
    }
    for body in [json.dumps(t) for t in trips]:
        t = [time.perf_counter()]
        trip = Trip.model_validate_json(body)
        t.append(time.perf_counter())
        frame = to_frame([trip.model_dump()], b.boroughs)
        t.append(time.perf_counter())
        joined = m[0].transform(frame)
        t.append(time.perf_counter())
        X = m[1].transform(joined)
        t.append(time.perf_counter())
        y = m[2].predict(X)
        t.append(time.perf_counter())
        PredictResponse(
            duration_min=round(float(y[0]), 2), route_seen=True, model_version="1"
        ).model_dump_json()
        t.append(time.perf_counter())
        for k, dt in zip(steps, np.diff(t) * 1000, strict=True):
            steps[k].append(dt)
    return {k: float(np.median(v)) for k, v in steps.items()}


async def load_test(trips: list[dict], users: int) -> dict:
    """`users` clients, each sending its next request as soon as the last one returns."""
    ms, queue = [], list(trips)

    async def user(c):
        while queue:
            t, s = queue.pop(), time.perf_counter()
            (await c.post("/predict", json=t)).raise_for_status()
            ms.append((time.perf_counter() - s) * 1000)

    async with httpx.AsyncClient(base_url=URL, timeout=30) as c:
        began = time.perf_counter()
        await asyncio.gather(*(user(c) for _ in range(users)))
        return pct(ms) | {"requests_per_second": len(ms) / (time.perf_counter() - began)}


async def health_during(path: str) -> float:
    """How long a health check waits while one slow request is being served."""
    async with httpx.AsyncClient(base_url=URL, timeout=30) as c:
        await c.get("/health")
        slow = asyncio.create_task(c.get(path))
        await asyncio.sleep(0.05)
        s = time.perf_counter()
        await c.get("/health")
        waited = (time.perf_counter() - s) * 1000
        await slow
        return waited


if __name__ == "__main__":
    trips = requests(1500)
    r = {
        "measured_at": datetime.now().isoformat(timespec="minutes"),
        "steps_ms": inside_one_request(trips[:500]),
    }
    for workers in (1, 2):
        with server("service.app:app", workers=workers) as start:
            asyncio.run(load_test(trips[:200], 4))  # warm up
            r[f"workers_{workers}"] = {"seconds_to_start": start} | {
                f"users_{u}": asyncio.run(load_test(trips, u)) for u in (1, 8)
            }
            if workers == 1:
                many = {"trips": trips[:1000]}
                ms = []
                for _ in range(20):
                    s = time.perf_counter()
                    httpx.post(f"{URL}/predict/batch", json=many, timeout=30).raise_for_status()
                    ms.append((time.perf_counter() - s) * 1000)
                r["batch_of_1000"] = pct(ms)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "blocking.py").write_text(BLOCKING)
        with server("blocking:app", cwd=tmp):
            r["health_wait_ms"] = {p: asyncio.run(health_during(f"/{p}")) for p in ("good", "bad")}
    save_result(10, {"service": r})
    print(json.dumps(r, indent=2))
