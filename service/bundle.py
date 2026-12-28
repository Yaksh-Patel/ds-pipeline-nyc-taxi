"""A model bundle: one folder with the model file and everything needed to trust it.

bundle/
  model.joblib      the fitted pipeline
  boroughs.json     zone id -> borough, needed to build features from a request
  metadata.json     version, hashes, package versions, data, metrics, golden rows
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Everything the pickled object is made of. pyarrow is here because pandas 3 keeps
# strings in Arrow arrays, and the fitted route table has a string column index.
PACKAGES = ["scikit-learn", "lightgbm", "pandas", "numpy", "pyarrow", "joblib"]


class BundleError(RuntimeError):
    """The bundle must not be served."""


@dataclass
class Bundle:
    model: object
    boroughs: dict[int, str]
    meta: dict

    def routes(self) -> set[tuple[int, int]]:
        return set(self.model.named_steps["history"].pair_.index)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_frame(trips: list[dict], boroughs: dict[int, str]) -> pd.DataFrame:
    """Request fields -> the columns the pipeline was trained on. The only copy of this logic."""
    d = pd.DataFrame(trips)
    at = pd.to_datetime(d["pickup_at"])
    return pd.DataFrame(
        {
            "PULocationID": d["pickup_zone"],
            "DOLocationID": d["dropoff_zone"],
            "pu_borough": d["pickup_zone"].map(boroughs),
            "do_borough": d["dropoff_zone"].map(boroughs),
            "VendorID": d["vendor_id"],
            "passenger_count": d["passenger_count"].astype("float64"),
            "hour": at.dt.hour,
            "dow": at.dt.day_of_week,  # Monday = 0, same as isodow - 1 in the training SQL
            "is_weekend": (at.dt.day_of_week >= 5).astype(int),
            "is_night": ((at.dt.hour >= 22) | (at.dt.hour < 6)).astype(int),
        }
    )


def save(folder: Path, model, boroughs: dict, version_: str, golden: list[dict], **facts) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    (folder / "boroughs.json").write_text(json.dumps(boroughs, indent=0))
    meta = {
        "name": "taxi-duration",
        "version": version_,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
        "files": {f: sha256(folder / f) for f in ("model.joblib", "boroughs.json")},
        **facts,
        "golden": {"inputs": golden, "outputs": model.predict(to_frame(golden, boroughs)).tolist()},
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load(folder: Path, expected_sha256: str | None = None) -> Bundle:
    """Check first, unpickle second, prove it third. Any failure raises."""
    meta = json.loads((folder / "metadata.json").read_text())

    for name, want in meta["files"].items():
        if sha256(folder / name) != want:
            raise BundleError(f"{name} does not match the hash in metadata.json")
    if expected_sha256 and meta["files"]["model.joblib"] != expected_sha256:
        raise BundleError("model.joblib is not the file this deployment was approved for")

    wrong = {p: (want, version(p)) for p, want in meta["packages"].items() if version(p) != want}
    if wrong:
        raise BundleError(f"package versions differ (saved with, running): {wrong}")

    model = joblib.load(folder / "model.joblib")
    boroughs = {int(k): v for k, v in json.loads((folder / "boroughs.json").read_text()).items()}

    got = model.predict(to_frame(meta["golden"]["inputs"], boroughs))
    if not np.allclose(got, meta["golden"]["outputs"], atol=1e-6):
        raise BundleError("the model loads but no longer gives the answers it was saved with")
    return Bundle(model, boroughs, meta)
