"""The API contract, tested in memory: no network, no Docker, no taxi files needed."""

import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service import bundle
from service.app import app
from taxi.data import RAW

TRIP = {
    "pickup_zone": 1,
    "dropoff_zone": 5,
    "pickup_at": "2024-01-16T17:30:00",
    "vendor_id": 2,
    "passenger_count": 1,
}


@pytest.fixture(scope="module")
def folder(small_model, tmp_path_factory):
    f = tmp_path_factory.mktemp("bundle")
    boroughs = {z: "Manhattan" if z <= 7 else "Queens" for z in range(1, 266)}
    bundle.save(f, small_model, boroughs, "test-1", [TRIP])
    return f


@pytest.fixture(scope="module")
def client(folder):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_DIR", str(folder))
        mp.delenv("MODEL_SHA256", raising=False)
        with TestClient(app, raise_server_exceptions=False) as c:  # `with` runs the lifespan
            yield c


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["model_version"] == "test-1"


def test_predict_returns_minutes_and_version(client):
    r = client.post("/predict", json=TRIP)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"duration_min", "route_seen", "model_version"}
    assert 1 < body["duration_min"] < 180
    assert body["route_seen"] is True and body["model_version"] == "test-1"


def test_missing_passenger_count_is_allowed(client):
    assert client.post("/predict", json=TRIP | {"passenger_count": None}).status_code == 200


def test_unseen_route_still_answers_and_says_so(client):
    r = client.post("/predict", json=TRIP | {"dropoff_zone": 200})
    assert r.status_code == 200 and r.json()["route_seen"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"pickup_zone": 0},
        {"pickup_zone": 999},
        {"pickup_at": "yesterday"},
        {"passenger_count": -1},
        {"passengers": 2},  # misspelt field
        {"trip_distance": 3.2},  # not known at pickup, so not accepted
    ],
)
def test_bad_input_is_refused(client, change):
    assert client.post("/predict", json=TRIP | change).status_code == 422


def test_batch_matches_single_and_keeps_order(client):
    trips = [TRIP | {"dropoff_zone": z} for z in range(1, 11)]
    many = client.post("/predict/batch", json={"trips": trips}).json()["predictions"]
    one_by_one = [client.post("/predict", json=t).json()["duration_min"] for t in trips]
    assert [p["duration_min"] for p in many] == one_by_one


def test_batch_size_is_limited(client):
    assert client.post("/predict/batch", json={"trips": []}).status_code == 422
    assert client.post("/predict/batch", json={"trips": [TRIP] * 1001}).status_code == 422


def test_utc_time_becomes_new_york_time(client):
    utc = client.post("/predict", json=TRIP | {"pickup_at": "2024-01-16T22:30:00Z"}).json()
    assert utc == client.post("/predict", json=TRIP).json()


def test_errors_do_not_leak_details(client, monkeypatch):
    def broken(*a):
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr("service.app.to_frame", broken)
    r = client.post("/predict", json=TRIP)
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}


def test_changed_file_is_refused(folder, tmp_path):
    for f in folder.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    with (tmp_path / "model.joblib").open("ab") as f:
        f.write(b"x")
    with pytest.raises(bundle.BundleError, match="hash"):
        bundle.load(tmp_path)
    # an intact file that is not the one the deployment approved is refused too
    approved = bundle.sha256(folder / "model.joblib")
    assert bundle.load(folder, approved).meta["version"] == "test-1"
    with pytest.raises(bundle.BundleError, match="approved"):
        bundle.load(folder, "0" * 64)


def test_wrong_package_version_is_refused(folder, monkeypatch):
    monkeypatch.setattr(bundle, "version", lambda p: "0.0.1")
    with pytest.raises(bundle.BundleError, match="versions differ"):
        bundle.load(folder)


def test_service_features_equal_training_features(may):
    """Training builds these columns in SQL, the service in pandas. They must agree."""
    d = may.sample(5_000, random_state=0).reset_index(drop=True)
    if not (RAW / "taxi_zone_lookup.csv").exists():  # same rule as the `may` fixture in conftest.py
        (pytest.fail if os.getenv("REQUIRE_DATA") else pytest.skip)("needs taxi_zone_lookup.csv")
    zones = pd.read_csv(RAW / "taxi_zone_lookup.csv", keep_default_na=False)
    boroughs = dict(zip(zones["LocationID"], zones["Borough"], strict=True))
    asked = d.rename(
        columns={"PULocationID": "pickup_zone", "DOLocationID": "dropoff_zone", "VendorID": "vendor_id"}
    )[["pickup_zone", "dropoff_zone", "pickup_at", "vendor_id", "passenger_count"]]
    built = bundle.to_frame(asked.to_dict("records"), boroughs)
    pd.testing.assert_frame_equal(built, d[list(built)], check_dtype=False)
