"""Part 10: turn the bare .joblib into a bundle the service can check. Needs `python -m taxi.model` first."""

import json

import joblib
import pandas as pd

from parts.part10_pickle import ORIGINAL, tidied
from service.bundle import BundleError, load, save, sha256
from taxi.data import PROCESSED, RAW, RESULTS, ROOT, TRAIN, VALID, save_result
from taxi.features import ZonePairHistory
from taxi.model import ARTIFACTS

BUNDLE = ARTIFACTS / "part10" / "bundle"
GOLDEN = [  # a normal trip, a missing count, an airport run at night, a rare route
    {
        "pickup_zone": 162,
        "dropoff_zone": 170,
        "pickup_at": "2024-05-21T17:37:32",
        "vendor_id": 2,
        "passenger_count": 2,
    },
    {
        "pickup_zone": 161,
        "dropoff_zone": 237,
        "pickup_at": "2024-05-18T11:05:00",
        "vendor_id": 1,
        "passenger_count": None,
    },
    {
        "pickup_zone": 132,
        "dropoff_zone": 230,
        "pickup_at": "2024-05-10T23:40:00",
        "vendor_id": 2,
        "passenger_count": 1,
    },
    {
        "pickup_zone": 132,
        "dropoff_zone": 172,
        "pickup_at": "2024-05-26T15:47:42",
        "vendor_id": 2,
        "passenger_count": 2,
    },
]


def zone_boroughs(**read_options) -> dict[int, str]:
    z = pd.read_csv(RAW / "taxi_zone_lookup.csv", **read_options)
    return dict(zip(z["LocationID"].tolist(), z["Borough"].tolist(), strict=True))


if __name__ == "__main__":
    quality = json.loads((RESULTS / "part00.json").read_text())
    months = TRAIN + VALID
    meta = save(
        BUNDLE,
        joblib.load(ARTIFACTS / "duration_model.joblib"),
        zone_boroughs(keep_default_na=False),  # the borough of zone 265 is the text "N/A"
        version_="1.0.0",
        golden=GOLDEN,
        output="predicted trip duration in minutes, at pickup",
        trained_on={
            "months": months,
            "rows": quality["rows"]["train"] + quality["rows"]["valid"],
            "sha256": {m: sha256(PROCESSED / f"trips_{m}.parquet") for m in months},
        },
        metrics={"test_month": "2024-05", "mae_min": quality["test"]["mae_final_refit_train_plus_valid"]},
    )
    load(BUNDLE)  # fails loudly if anything is off
    ZonePairHistory.transform = tidied  # the silent edit from part10_pickle: is it caught?
    try:
        load(BUNDLE)
        caught = "no"
    except BundleError as e:
        caught = str(e)
    finally:
        ZonePairHistory.transform = ORIGINAL
    sizes = {f.name: f.stat().st_size for f in sorted(BUNDLE.iterdir())}
    save_result(10, {"bundle": {"bytes": sizes, "metadata": meta, "silent_edit": caught}})
    print(caught)
    print(BUNDLE.relative_to(ROOT), sizes)
    print(json.dumps(meta, indent=2))
